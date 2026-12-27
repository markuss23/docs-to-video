import sqlite3
import threading
import time
from unittest.mock import ANY

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from test_graph import APPROVE, FakeLLM, board, fake_voice
from videomaker import graph, server, voice as voices
from videomaker.models import Settings

BASE = "http://127.0.0.1:8000"
VIDEO = b"0123456789"
DEFAULTS = Settings().model_dump()


class App:
    def __init__(self, projects, llm):
        self.http = TestClient(server.create_app(projects, llm), base_url=BASE)

    def upload(self, *names):
        reply = self.http.post("/api/projects", files=[("files", (n, f"text {n}")) for n in names or ["a.txt"]])
        assert reply.status_code == 201, reply.text
        return reply.json()["id"]

    def get(self, pid):
        return self.http.get(f"/api/projects/{pid}").json()

    def wait(self, pid):
        """Return the project once its run has ended."""
        return until(lambda: (p := self.get(pid))["status"] != "running" and p)

    def resume(self, pid, answer, ask_id=None):
        body = {"ask_id": ask_id or self.get(pid)["ask_id"], "answer": answer}
        return self.http.post(f"/api/projects/{pid}/resume", json=body).status_code

    def retry(self, pid):
        return self.http.post(f"/api/projects/{pid}/retry").status_code


def until(condition):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        if result := condition():
            return result
        time.sleep(0.01)
    raise AssertionError("Timed out")


class GatedLLM(FakeLLM):
    """Waits for `gate` in every call; `fail` makes the calls raise."""

    def __init__(self, *boards):
        super().__init__(*boards)
        self.gate, self.fail = threading.Event(), None
        self.gate.set()

    def _pass(self):
        assert self.gate.wait(10)
        if self.fail:
            raise self.fail

    def with_structured_output(self, *args, **kwargs):
        self._pass()
        return super().with_structured_output(*args, **kwargs)

    def invoke(self, *args, **kwargs):
        self._pass()
        return super().invoke(*args, **kwargs)


@pytest.fixture(autouse=True)
def fake_render(monkeypatch):
    monkeypatch.setattr(graph, "check_tools", lambda: None)
    fake_voice(monkeypatch)
    monkeypatch.setattr(graph, "check_scene", lambda *_: [])
    monkeypatch.setattr(graph, "render_scene", lambda html, out, *_: out.write_bytes(VIDEO))
    monkeypatch.setattr(graph, "join_parts", lambda parts, out: out.write_bytes(VIDEO))


@pytest.fixture
def llm():
    return GatedLLM(board("A", "B"), board("C"), board("D"))


@pytest.fixture
def app(tmp_path, llm):
    return App(tmp_path, llm)


def test_whole_project(app, tmp_path):
    pid = app.upload("a.txt", "b.txt")
    project = app.wait(pid)
    ask_id, document = project.pop("ask_id"), project.pop("document")
    assert document
    assert ask_id and project == {
        "id": pid, "name": "a.txt, b.txt", "title": "Board", "settings": DEFAULTS, "status": "review", "step": None, "progress": None, "error": None,
        "ask": {"type": "storyboard", "storyboard": board("A", "B"), "error": None}, "video_url": None,
        "costs": {"usd": 0, "models": []},
    }

    assert app.resume(pid, APPROVE) == 202
    project = app.wait(pid)
    urls = [scene.pop("video_url") for scene in project["ask"]["scenes"]]
    assert project["ask"] == {
        "type": "scenes", "error": None,
        "scenes": [{"index": 0, "title": "A", "problems": []}, {"index": 1, "title": "B", "problems": []}],
    }
    assert str(tmp_path) not in str(project)
    assert [app.http.get(url).content for url in urls] == [VIDEO, VIDEO]

    assert app.resume(pid, APPROVE) == 202
    project = app.wait(pid)
    assert (project["status"], project["ask"]) == ("done", None)
    # Nothing was recorded: unknown, not free.
    assert project["costs"] is None and app.http.get("/api/projects").json()[0]["usd"] is None
    reply = app.http.get(project["video_url"], headers={"Range": "bytes=2-4"})
    assert (reply.status_code, reply.content, reply.headers["content-type"]) == (206, b"234", "video/mp4")
    assert reply.headers["content-range"] == "bytes 2-4/10"
    assert app.retry(pid) == 409


def test_scene_without_video(app, monkeypatch):
    def broken(html, out, *_):
        raise graph.SceneError("broken")

    monkeypatch.setattr(graph, "render_scene", broken)
    pid = app.upload()
    app.wait(pid)
    app.resume(pid, APPROVE)
    scene = app.wait(pid)["ask"]["scenes"][0]
    assert scene == {"index": 0, "title": "A", "problems": ["broken"], "video_url": None}


def test_running_project_cannot_start_again(app, llm):
    llm.gate.clear()
    pid = app.upload()
    until(lambda: app.get(pid)["step"] == "storyboard")
    assert (app.retry(pid), app.resume(pid, APPROVE, "x")) == (409, 409)
    llm.gate.set()
    ask_id = app.wait(pid)["ask_id"]

    llm.gate.clear()
    codes = []
    clicks = [threading.Thread(target=lambda: codes.append(app.resume(pid, APPROVE, ask_id))) for _ in range(5)]
    for click in clicks:
        click.start()
    for click in clicks:
        click.join()
    assert sorted(codes) == [202, 409, 409, 409, 409]
    project = until(lambda: (p := app.get(pid))["step"] and p)
    assert (project["step"], project["progress"]) == ("build_scene", {"done": 0, "total": 2})
    assert project["ask_id"] is None
    llm.gate.set()
    assert app.wait(pid)["ask"]["type"] == "scenes"
    assert len(llm.scene_prompts) == 2


def test_stale_ask_id_and_invalid_answer(app):
    pid = app.upload()
    old = app.wait(pid)["ask_id"]
    assert app.resume(pid, {}) == 202
    project = app.wait(pid)
    assert project["ask"]["error"] and project["ask_id"] != old
    assert app.resume(pid, APPROVE, old) == 409
    assert app.get(pid) == project


def test_failed_run_and_retry(app, llm, tmp_path, monkeypatch, caplog):
    def fail_second(html, out, *_):
        if "v2" in html:
            raise RuntimeError("disk is full")
        out.write_bytes(VIDEO)

    pid = app.upload()
    app.wait(pid)
    with monkeypatch.context() as patch:
        patch.setattr(graph, "render_scene", fail_second)
        app.resume(pid, APPROVE)
        project = app.wait(pid)
    assert (project["status"], project["error"]) == ("failed", "disk is full")
    assert "Traceback" in caplog.text
    assert App(tmp_path, llm).get(pid)["error"] == "disk is full"  # after a restart too

    gate = threading.Event()
    monkeypatch.setattr(graph, "render_scene", lambda html, out, *_: gate.wait(10) and out.write_bytes(VIDEO))
    assert app.retry(pid) == 202
    project = until(lambda: (p := app.get(pid))["progress"] and p)
    assert (project["step"], project["error"]) == ("preview_scene", None)
    assert project["progress"] == {"done": 1, "total": 2}
    gate.set()
    assert app.wait(pid)["status"] == "review"
    # Neither scene is paid for again.
    assert len(llm.scene_prompts) == 2


def test_restart(app, llm, tmp_path):
    waiting = app.upload("waiting.txt")
    before = app.wait(waiting)
    llm.gate.clear()
    killed = app.upload("killed.txt")
    until(lambda: app.get(killed)["step"] == "storyboard")

    new = App(tmp_path, FakeLLM(board("N")))
    assert new.http.get("/api/projects").json() == [
        {"id": killed, "name": "killed.txt", "title": None, "document": ANY, "settings": DEFAULTS, "status": "failed", "video_url": None, "usd": 0},
        {"id": waiting, "name": "waiting.txt", "title": "Board", "document": ANY, "settings": DEFAULTS, "status": "review", "video_url": None, "usd": 0},
    ]
    assert new.get(waiting) == before
    assert new.get(killed)["error"] == server.INTERRUPTED
    # End the old run before the new one: a real restart kills it.
    llm.fail = RuntimeError("killed")
    llm.gate.set()
    app.wait(killed)
    assert new.retry(killed) == 202
    assert new.wait(killed)["ask"]["storyboard"] == board("N")


def test_untrusted_file_names(app, tmp_path):
    names = ["../../evil.txt", "..\\evil.txt", "/etc/EVIL.txt", "x" * 300 + ".txt", "a\x01b.txt"]
    pid = app.upload(*names)
    assert app.wait(pid)["status"] == "review"
    saved = {p.name: p.read_text() for p in (tmp_path / pid / "sources").iterdir()}
    assert len(saved) == len(names) and all(name.endswith(".txt") for name in saved)
    assert {"evil.txt", "evil (2).txt"} <= saved.keys()
    assert not list(tmp_path.parent.glob("*.txt")) and not list(tmp_path.glob("*.txt"))


def test_another_video_from_the_same_documents(app, tmp_path):
    first = app.upload("b.txt", "a.txt")
    app.wait(first)
    (tmp_path / first / "image-1.txt").write_text("paid")
    second = app.http.post("/api/projects", data={"source": first, "length": "short"}).json()["id"]
    assert app.wait(second)["status"] == "review"
    again, other = app.upload("a.txt", "b.txt"), app.upload("a.txt")
    documents = [app.wait(pid)["document"] for pid in (first, second, again, other)]
    assert documents[0] == documents[1] == documents[2] != documents[3]
    for pid in (again, other):
        assert app.http.delete(f"/api/projects/{pid}").status_code == 204
    assert app.http.delete(f"/api/projects/{first}").status_code == 204
    folder = tmp_path / second
    assert (folder / "sources" / "b.txt").read_text() == "text b.txt" and (folder / "image-1.txt").exists()
    assert app.get(second)["name"] == "b.txt, a.txt" and app.get(second)["document"] == documents[0]
    assert [p["id"] for p in app.http.get("/api/projects").json()] == [second]


@pytest.mark.parametrize(("source", "files", "status"), [("..", [], 404), ("x", [], 404), ("", [], 400), ("x", ["a.txt"], 400)])
def test_bad_source_of_documents(app, tmp_path, source, files, status):
    reply = app.http.post("/api/projects", data={"source": source}, files=[("files", (n, "text")) for n in files])
    assert reply.status_code == status
    assert not list((tmp_path).glob("*/sources"))


@pytest.mark.parametrize("name", ["..", "a/.."])
def test_unusable_file_name(app, name):
    assert app.http.post("/api/projects", files=[("files", (name, "x"))]).status_code == 400
    assert app.http.get("/api/projects").json() == []


def test_no_file(app):
    assert app.http.post("/api/projects").status_code == 400
    assert app.http.post("/api/projects", files=[("files", ("", ""))]).status_code in (400, 422)


def test_unknown_project_and_video(app):
    pid = app.upload()
    app.wait(pid)
    for path in ("x", f"{'0' * 32}", f"{pid}/video.mp4", f"{pid}/scenes/x.mp4", f"{pid}/scenes/..%2Fsources%2Fa.txt",
                 "%2e%2e/scenes/state.db", f"{pid}/scenes/%2e%2e"):
        assert app.http.get(f"/api/projects/{path}").status_code == 404, path
    assert app.retry("x") == 404 and app.http.post("/api/projects/x/resume", json={"ask_id": "", "answer": {}}).status_code == 404


@pytest.mark.parametrize(
    ("headers", "code"),
    [
        ({}, 201),
        ({"Origin": BASE}, 201),
        ({"Origin": "http://localhost:8000", "Host": "localhost:8000"}, 201),
        ({"Origin": "https://evil.example"}, 403),
        ({"Origin": "http://127.0.0.1:9000"}, 403),
        ({"Origin": "null"}, 403),
        ({"Origin": "http://evil.example:8000", "Host": "evil.example:8000"}, 400),
        ({"Host": "localhost.evil.example"}, 400),
    ],
)
def test_foreign_sites_are_rejected(app, headers, code):
    reply = app.http.post("/api/projects", files={"files": ("a.txt", "x")}, headers=headers)
    assert reply.status_code == code
    projects = app.http.get("/api/projects").json()
    assert len(projects) == (code == 201)
    for project in projects:
        app.wait(project["id"])


def test_foreign_host_cannot_read(app):
    assert app.http.get("/api/projects", headers={"Host": "evil.example"}).status_code == 400


def test_page(tmp_path, llm, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<p>page")
    (web / "app.js").write_text("1")
    monkeypatch.setattr(server, "WEB", web)
    http = App(tmp_path / "projects", llm).http
    reply = http.get("/")
    assert (reply.text, reply.headers["content-security-policy"]) == ("<p>page", "default-src 'self'; img-src 'self' data:")
    assert http.get("/web/app.js").text == "1"


def test_claude_calls_are_counted_even_when_the_run_fails(app, llm, monkeypatch):
    def model(messages):
        usage = {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}
        return GenericFakeChatModel(messages=iter([AIMessage("<html></html>", usage_metadata=usage)])).invoke(messages)

    def broken(html, out, *_):
        raise RuntimeError("disk is full")

    monkeypatch.setattr(llm, "invoke", model)
    monkeypatch.setattr(graph, "render_scene", broken)
    pid = app.upload()
    app.wait(pid)
    app.resume(pid, APPROVE)
    project = app.wait(pid)
    assert project["status"] == "failed"
    # Two scenes, each 1000 x $4 + 500 x $20 per million.
    usd = pytest.approx(0.028)
    expected = {"model": graph.MODEL, "input": 2000, "output": 1000, "characters": 0, "usd": usd}
    assert project["costs"] == {"usd": usd, "models": [expected]}
    card = app.http.get("/api/projects").json()[0]
    assert (card["usd"], card["video_url"]) == (usd, project["video_url"])


def test_voice_choice(app, monkeypatch):
    used = []
    monkeypatch.setattr(graph, "check_voice", used.append)
    for voice, code in (("elevenlabs", 201), ("openai", 201), ("none", 201), ("other", 422)):
        reply = app.http.post("/api/projects", files={"files": ("a.txt", "x")}, data={"voice": voice})
        assert reply.status_code == code
        if code == 201:
            assert app.wait(reply.json()["id"])["settings"]["voice"] == voice
    assert used == ["elevenlabs", "openai", "none"]


def test_settings_are_used_and_shown(app, monkeypatch):
    spoken, checked, rendered = [], [], []
    speak = graph.speak
    monkeypatch.setattr(graph, "speak", lambda *args: spoken.append(args[2:]) or speak(*args))
    monkeypatch.setattr(graph, "check_scene", lambda html, duration, format: checked.append(format) or [])
    monkeypatch.setattr(graph, "render_scene", lambda html, out, audio, format: rendered.append(format) or out.write_bytes(VIDEO))
    chosen = {
        "length": "long", "motion": "calm", "look": "dark", "format": "tall", "language": "en", "audience": "experts",
        "tone": "sales", "color": "#ff0000", "note": "x", "voice_id": "cedar", "voice_name": "Cedar", "tempo": "fast",
        "voice": "openai", "auto": True,
    }
    reply = app.http.post("/api/projects", files={"files": ("a.txt", "x")}, data=chosen)
    project = app.wait(reply.json()["id"])
    assert (project["status"], project["settings"]) == ("done", chosen)
    assert app.http.get("/api/projects").json()[0]["settings"] == chosen
    assert set(spoken) == {("openai", "cedar", "fast")} and set(checked) == set(rendered) == {"tall"}


@pytest.mark.parametrize("wrong", [{"voice_id": "nobody"}, {"voice": "elevenlabs", "voice_id": "../x"}, {"color": "red"}])
def test_wrong_settings(app, wrong):
    assert app.http.post("/api/projects", files={"files": ("a.txt", "x")}, data=wrong).status_code == 422


def test_voices(app, monkeypatch):
    assert app.http.get("/api/voices/openai").json()[0]["id"] == voices.VOICE
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    reply = app.http.get("/api/voices/elevenlabs")
    assert reply.status_code == 502 and "ELEVENLABS_API_KEY" in reply.json()["detail"]


def test_browser_always_asks_for_a_new_interface(app):
    for path in ("/", "/web/app.js", "/web/style.css"):
        assert app.http.get(path).headers["cache-control"] == "no-cache"


def test_auto_approval(app):
    reply = app.http.post("/api/projects", files={"files": ("a.txt", "x")}, data={"auto": "true"})
    assert app.wait(reply.json()["id"])["status"] == "done"


def test_preferences_are_sent_with_the_upload(app, llm):
    files = {"files": ("a.txt", "x")}
    chosen = {"length": "short", "motion": "lively", "look": "colorful", "note": "pro děti"}
    app.wait(app.http.post("/api/projects", files=files, data=chosen).json()["id"])
    for text in ("30 to 60 seconds", "lively: ", "playful", "pro děti"):
        assert text in llm.board_prompts[0]
    assert app.http.post("/api/projects", files=files, data={"length": "endless"}).status_code == 422


def test_delete_project(app, llm, tmp_path):
    kept, pid = app.upload("kept.txt"), app.upload("secret.txt")
    before = app.wait(kept)
    app.wait(pid)
    llm.gate.clear()
    app.resume(pid, {"action": "revise", "feedback": "x"})
    until(lambda: app.get(pid)["step"] == "storyboard")
    assert app.http.delete(f"/api/projects/{pid}").status_code == 409
    llm.gate.set()
    app.wait(pid)

    assert app.http.delete(f"/api/projects/{pid}").status_code == 204
    folder = next(tmp_path.rglob(f"{kept}/sources")).parents[1]
    assert sorted(p.name for p in folder.iterdir() if p.is_dir()) == [kept]
    with sqlite3.connect(folder / "state.db") as db:
        for table in ("checkpoints", "writes"):
            assert db.execute(f"SELECT DISTINCT thread_id FROM {table}").fetchall() == [(kept,)]
    assert app.http.delete(f"/api/projects/{pid}").status_code == 404
    assert [p["id"] for p in app.http.get("/api/projects").json()] == [kept]
    assert app.get(kept) == before


@pytest.mark.parametrize("name", ["..", "%2e%2e", "state.db", "x"])
def test_only_projects_can_be_deleted(app, tmp_path, name):
    pid = app.upload()
    app.wait(pid)
    assert app.http.delete(f"/api/projects/{name}").status_code in (404, 405)
    assert app.get(pid)["status"] == "review"
