"""Local web app around the graph: uploads, background runs, reviews and videos."""

import hashlib
import logging
import re
import shutil
import sqlite3
import threading
import uuid
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from videomaker import costs, voice as voices
from videomaker.graph import MODEL, build_graph
from videomaker.models import NewProject, Preferences, Progress, Project, ProjectCard, ScenePreview, ScenesAsk, Settings, StoryboardAsk

WEB = Path(__file__).parent / "web"
STEPS = ("ingest", "storyboard", "narrate", "build_scene", "preview_scene", "render")
INTERRUPTED = "Zpracování se nedokončilo, protože se aplikace mezitím ukončila. Zkuste to znovu."

log = logging.getLogger(__name__)


class Resume(BaseModel):
    ask_id: str
    answer: dict[str, Any]


def _config(project_id: str) -> dict:
    return {"configurable": {"thread_id": project_id}}


def _base_name(filename: str | None) -> str:
    """Reduce an untrusted name to a plain file name; empty when nothing usable is left."""
    name = re.sub(r"[\x00-\x1f\x7f]", "", re.split(r"[/\\]", filename or "")[-1])
    # File systems allow 255 bytes and a character takes up to 4. The end holds the extension.
    return name[-60:] if name.strip(". ") else ""


def _save(upload: UploadFile, name: str, folder: Path) -> Path:
    path, number = folder / name, 1
    while True:
        try:
            # "x" lets the file system decide what is the same name (case, Unicode forms).
            with path.open("xb") as out:
                shutil.copyfileobj(upload.file, out)
            return path
        except FileExistsError:
            number += 1
            path = folder / f"{Path(name).stem} ({number}){Path(name).suffix}"


@cache  # uploaded files never change, and the list of projects is read every second
def _document_id(*files: Path) -> str:
    """Identify the documents by what is in them, so that a file uploaded again belongs to its earlier videos."""
    digests = sorted(hashlib.sha256(file.read_bytes()).hexdigest() for file in files if file.exists())
    return hashlib.sha256("".join(digests).encode()).hexdigest()[:16]


def create_app(projects: Path, llm) -> FastAPI:
    costs.check_prices(MODEL, voices.MODEL, voices.ELEVEN_MODEL)
    projects = projects.resolve()
    projects.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(projects / "state.db", check_same_thread=False))
    graph = build_graph(llm, saver)
    # The lock guards `running` and the error files, and keeps them consistent with the saved state.
    lock = threading.Lock()
    running: set[str] = set()

    app = FastAPI(openapi_url=None)

    @app.middleware("http")
    async def protect(request: Request, call_next):
        origin = request.headers.get("origin")
        # The Host is already checked, so an equal Origin can only be this app.
        if request.method not in ("GET", "HEAD") and origin not in (None, f"http://{request.headers['host']}"):
            return PlainTextResponse("Foreign origin", status_code=403)
        response = await call_next(request)
        # Bootstrap draws its form controls with data: images.
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:"
        # default-src does not stop other sites from framing the app and stealing clicks.
        response.headers["X-Frame-Options"] = "DENY"
        # Otherwise browsers guess how long to keep a file and mix a new page with an old script after an update.
        if request.url.path == "/" or request.url.path.startswith("/web/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    # Added last, so it runs first.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"], www_redirect=False)

    def error_file(project_id: str) -> Path:
        # A file, so that the reason of a failure survives a restart of the app.
        return projects / project_id / "error.txt"

    def describe(project_id: str) -> Project:
        """Build the project for the API. Call with the lock held."""
        state = graph.get_state(_config(project_id))
        if not state.values:
            raise HTTPException(404, "Projekt neexistuje")
        project = Project(
            id=project_id,
            name=", ".join(Path(source).name for source in state.values["sources"]),
            document=_document_id(*(projects / project_id / "sources" / Path(s).name for s in state.values["sources"])),
            title=state.values.get("storyboard", {}).get("title"),
            settings=Settings(
                **state.values.get("preferences", {}),
                voice=state.values.get("voice", "openai"),
                auto=state.values.get("auto", False),
            ),
            status="failed",
            costs=costs.summary(projects / project_id),
        )
        url = f"/api/projects/{project_id}"
        if project_id in running:
            project.status = "running"
            if state.tasks and state.tasks[0].name in STEPS:
                project.step = state.tasks[0].name
            if project.step in ("build_scene", "preview_scene"):
                done = sum(task.result is not None for task in state.tasks)
                project.progress = Progress(done=done, total=len(state.tasks))
        # Before the interrupt: a run can fail with its question still open, and that must be seen.
        elif error_file(project_id).exists():
            project.error = error_file(project_id).read_text()
        elif state.interrupts:
            project.status, project.ask_id = "review", state.interrupts[0].id
            ask = state.interrupts[0].value
            if ask["type"] == "scenes":
                previews = [
                    ScenePreview(**scene, video_url=scene["video"] and f"{url}/scenes/{Path(scene['video']).name}")
                    for scene in ask["scenes"]
                ]
                project.ask = ScenesAsk(type="scenes", scenes=previews, error=ask["error"])
            else:
                project.ask = StoryboardAsk(**ask)
        elif state.values.get("video"):
            project.status, project.video_url = "done", f"{url}/video.mp4"
            if not project.costs.models:
                project.costs = None  # made before costs were recorded, so not free but unknown
        else:
            project.error = INTERRUPTED
        return project

    def start(project_id: str, value: Command | None = None) -> None:
        """Run the graph in the background. Call with the lock held, after checking the status."""

        def run():
            error = None
            try:
                spending = costs.ClaudeCosts(projects / project_id, MODEL)
                graph.invoke(value, {**_config(project_id), "callbacks": [spending]})
            except Exception as e:
                log.exception("Project %s failed", project_id)
                error = str(e) or type(e).__name__
            with lock:
                running.discard(project_id)
                if error:
                    error_file(project_id).write_text(error, errors="replace")

        error_file(project_id).unlink(missing_ok=True)
        running.add(project_id)
        threading.Thread(target=run, daemon=True).start()

    def video(project_id: str, name: str) -> FileResponse:
        path = projects / project_id / name
        if not re.fullmatch(r"[0-9a-f]{32}", project_id) or not path.is_file():
            raise HTTPException(404, "Video neexistuje")
        return FileResponse(path)

    @app.get("/api/projects")
    def list_projects() -> list[ProjectCard]:
        # The mtime of `sources` stays at the upload, unlike that of the project folder.
        folders = sorted(projects.glob("*/sources"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        found = []
        for folder in folders:
            try:
                with lock:
                    project = describe(folder.parent.name)
            except HTTPException:
                continue  # the upload did not finish
            usd = project.costs.usd if project.costs else None
            card = project.model_dump(include={"id", "name", "title", "document", "settings", "status", "video_url"})
            found.append(ProjectCard(**card, usd=usd))
        return found

    def reuse(project_id: str, folder: Path) -> list[str]:
        """Copy the files of a project, so that either project can be deleted. Call with the lock held."""
        describe(project_id)  # also refuses ids that are not projects
        folder.mkdir(parents=True)
        names = [Path(source).name for source in graph.get_state(_config(project_id)).values["sources"]]
        for name in names:
            shutil.copyfile(projects / project_id / "sources" / name, folder / name)
        # The descriptions of pictures are already paid for.
        for path in (projects / project_id).glob("image-*.txt"):
            shutil.copyfile(path, folder.parent / path.name)
        return [str(folder / name) for name in names]

    @app.post("/api/projects", status_code=201)
    def create_project(new: Annotated[NewProject, Form()]):
        if bool(new.files) == bool(new.source):
            raise HTTPException(400, "Vyberte soubory, nebo projekt, ze kterého se vezmou")
        names = [_base_name(file.filename) for file in new.files]
        if not all(names):
            raise HTTPException(400, "Soubor nemá použitelný název")
        project_id = uuid.uuid4().hex
        folder = projects / project_id / "sources"
        if new.source:
            with lock:  # or the project could be deleted meanwhile
                sources = reuse(new.source, folder)
        else:
            folder.mkdir(parents=True)
            sources = [str(_save(file, name, folder)) for file, name in zip(new.files, names)]
        # Saving the input first makes the project exist now, and a first run the same as a retry.
        with lock:
            graph.update_state(
                _config(project_id),
                {
                    "sources": sources, "project_dir": str(folder.parent), "voice": new.voice,
                    "auto": new.auto,
                    "preferences": new.model_dump(include=set(Preferences.model_fields)),
                },
                as_node="__start__",
            )
            start(project_id)
        return {"id": project_id}

    @app.get("/api/voices/{provider}")
    def list_voices(provider: Literal["openai", "elevenlabs"]) -> list[dict[str, str]]:
        try:
            return [{"id": id, "name": name} for id, name in voices.list_voices(provider).items()]
        except (RuntimeError, OSError) as e:
            raise HTTPException(502, str(e))

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str) -> Project:
        with lock:
            return describe(project_id)

    @app.delete("/api/projects/{project_id}", status_code=204)
    def delete_project(project_id: str):
        with lock:
            # Also refuses ids that are not projects, so only a project's folder can be removed.
            if describe(project_id).status == "running":
                raise HTTPException(409, "Projekt se právě zpracovává, smazat půjde až potom")
            # Files first: when that fails, the project stays listed and can be deleted again.
            shutil.rmtree(projects / project_id)
            saver.delete_thread(project_id)

    @app.post("/api/projects/{project_id}/resume", status_code=202)
    def resume(project_id: str, body: Resume):
        with lock:
            if describe(project_id).ask_id != body.ask_id:
                raise HTTPException(409, "Projekt už na tuto odpověď nečeká")
            # Keyed by id, because LangGraph would take a bare {} for an empty map of answers.
            start(project_id, Command(resume={body.ask_id: body.answer}))

    @app.post("/api/projects/{project_id}/retry", status_code=202)
    def retry(project_id: str):
        with lock:
            if describe(project_id).status != "failed":
                raise HTTPException(409, "Opakovat jde jen projekt, který selhal")
            start(project_id)

    @app.get("/api/projects/{project_id}/scenes/{name}")
    def scene_video(project_id: str, name: str):
        return video(project_id, name)

    @app.get("/api/projects/{project_id}/video.mp4")
    def final_video(project_id: str):
        return video(project_id, "video.mp4")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/web", StaticFiles(directory=WEB, check_dir=False))
    return app
