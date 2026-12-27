"""LangGraph pipeline: documents -> storyboard -> HTML scenes -> MP4, with two human reviews."""

import hashlib
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import ModelRefusalError, OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, StateGraph
from langgraph.types import Command, RetryPolicy, Send, interrupt
from pydantic import ValidationError

from videomaker import documents
from videomaker.models import Preferences, ReviseScenes, ReviseStoryboard, ScenesAnswer, Storyboard, StoryboardAnswer
from videomaker.prompts import (
    AUDIENCES,
    FORMATS,
    LANGUAGES,
    LENGTHS,
    LOOKS,
    MOTIONS,
    NO_VOICE,
    SCENE_PROMPT,
    STORYBOARD_PROMPT,
    TONES,
)
from videomaker.render import (
    MAX_SCENE_SECONDS,
    SIZES,
    VOICE_DELAY,
    SceneError,
    check_scene,
    check_tools,
    join_parts,
    render_scene,
)
from videomaker.voice import check_voice, speak

MODEL = "claude-opus-5-6"
MAX_FIXES = 2
MAX_NARRATION = 1000  # characters, roughly the longest scene; stops hopeless texts before they are paid for


class State(TypedDict, total=False):
    sources: list[str]
    project_dir: str
    voice: str
    auto: bool
    preferences: dict[str, Any]
    context: str
    storyboard: dict[str, Any]
    feedback: str | None
    voices: list[dict[str, Any] | None]
    scenes: Annotated[dict[int, dict[str, Any]], lambda old, new: {**old, **new}]
    error: str | None
    video: str | None


class PreviewJob(TypedDict):
    project_dir: str
    format: str
    index: int
    html: str
    problems: list[str]
    video: str | None
    audio: str | None


class SceneJob(PreviewJob):
    storyboard: dict[str, Any]
    feedback: str


def make_llm() -> ChatAnthropic:
    # The default is no timeout at all. While streaming it limits the gap between chunks, not the total.
    return ChatAnthropic(
        model=MODEL, max_tokens=64000, streaming=True, timeout=300, output_config={"effort": "high"}
    )


def _preferences(state: State) -> Preferences:
    # Older projects have fewer of them, or none; the defaults say how those were made.
    return Preferences.model_validate(state.get("preferences", {}))


def review_storyboard(state: State) -> Command[Literal["storyboard", "narrate", "review_storyboard"]]:
    if state.get("auto") and not state.get("error"):
        return Command(goto="narrate")
    answer = interrupt(
        {"type": "storyboard", "storyboard": state["storyboard"], "error": state.get("error")}
    )

    try:
        answer = StoryboardAnswer.validate_python(answer)
    except ValidationError as e:
        return Command(goto="review_storyboard", update={"error": str(e)})
    if isinstance(answer, ReviseStoryboard):
        return Command(goto="storyboard", update={"feedback": answer.feedback, "error": None})
    storyboard = answer.storyboard.model_dump() if answer.storyboard else state["storyboard"]
    return Command(goto="narrate", update={"storyboard": storyboard, "error": None})


def narrate(state: State) -> Command[Literal["build_scene", "review_storyboard"]]:
    """Record the voice before the scenes are built, because it decides how long they last."""
    folder = Path(state["project_dir"])
    scenes = state["storyboard"]["scenes"]
    chosen = _preferences(state)
    if state["voice"] == "none":
        scenes = [{**scene, "narration": ""} for scene in scenes]

    def too_long(numbers: list[int]) -> Command:
        error = f"Narration is too long in scenes: {', '.join(map(str, numbers))}. Shorten it or split the scene."
        return Command(goto="review_storyboard", update={"error": error})

    if long := [i for i, scene in enumerate(scenes, 1) if len(scene["narration"]) > MAX_NARRATION]:
        return too_long(long)

    def read(scene: dict) -> dict | None:
        if not scene["narration"].strip():
            return None
        return speak(scene["narration"], folder, state["voice"], chosen.voice_id, chosen.tempo)

    # ElevenLabs allows 2 requests at once on its lowest plan.
    with ThreadPoolExecutor(2) as pool:
        voices = list(pool.map(read, scenes))
    needed = [math.ceil((v["seconds"] + VOICE_DELAY + 0.5) * 10) / 10 if v else 0 for v in voices]
    if long := [i for i, seconds in enumerate(needed, 1) if seconds > MAX_SCENE_SECONDS]:
        return too_long(long)
    timed = [{**scene, "duration": max(scene["duration"], seconds)} for scene, seconds in zip(scenes, needed)]
    storyboard = {**state["storyboard"], "scenes": timed}
    jobs = [
        Send(
            "build_scene",
            {
                "project_dir": state["project_dir"], "format": chosen.format, "index": i, "storyboard": storyboard, "html": "",
                "feedback": "", "problems": [], "video": None, "audio": voice and voice["path"],
            },
        )
        for i, voice in enumerate(voices)
    ]
    return Command(goto=jobs, update={"storyboard": storyboard, "voices": voices})


def review_scenes(state: State) -> Command[Literal["build_scene", "render", "review_scenes"]]:
    storyboard, scenes = state["storyboard"], state["scenes"]
    warnings = [[voice["warning"]] if voice and voice["warning"] else [] for voice in state["voices"]]
    # Go by the storyboard: a reused thread can hold more scenes from its previous run.
    previews = [
        {"index": i, "title": s["title"], **scenes[i], "problems": scenes[i]["problems"] + warnings[i]}
        for i, s in enumerate(storyboard["scenes"])
    ]
    fine = not state.get("error") and all(p["video"] and not p["problems"] for p in previews)
    if state.get("auto") and fine:
        return Command(goto="render")
    answer = interrupt({"type": "scenes", "scenes": previews, "error": state.get("error")})

    def again(error: str) -> Command:
        return Command(goto="review_scenes", update={"error": error})

    try:
        answer = ScenesAnswer.validate_python(answer)
    except ValidationError as e:
        return again(str(e))
    if not isinstance(answer, ReviseScenes):
        return Command(goto="render", update={"error": None})
    jobs = []
    for index, feedback in answer.feedback.items():
        if index not in range(len(storyboard["scenes"])):
            return again(f"Unknown scene: {index}")
        voice = state["voices"][index]
        job = {
            "project_dir": state["project_dir"], "format": _preferences(state).format, "index": index, "storyboard": storyboard,
            "feedback": feedback, "audio": voice and voice["path"], **scenes[index],
        }
        jobs.append(Send("build_scene", job))
    return Command(goto=jobs, update={"error": None})


def render(state: State) -> Command[Literal["review_scenes"]] | dict:
    videos = [state["scenes"][i]["video"] for i in range(len(state["storyboard"]["scenes"]))]
    missing = [str(i) for i, video in enumerate(videos, 1) if not video]
    if missing:
        return Command(goto="review_scenes", update={"error": f"Scenes without video: {', '.join(missing)}"})
    out = Path(state["project_dir"]) / "video.mp4"
    join_parts([Path(video) for video in videos], out)
    return {"video": str(out)}


def preview_scene(job: PreviewJob) -> dict:
    index, html, problems = job["index"], job["html"], job["problems"]
    # The hash gives every version its own URL, so browsers never show a stale preview.
    name = f"scene-{index}-{hashlib.sha256(html.encode(errors='replace')).hexdigest()[:12]}.mp4"
    video = str(Path(job["project_dir"]) / name) if html else None
    if video and video != job["video"]:
        try:
            render_scene(html, Path(video), job["audio"] and Path(job["audio"]), job["format"])
        except SceneError as e:
            video = None
            problems = list(dict.fromkeys([*problems, str(e)]))
    return {"scenes": {index: {"html": html, "problems": problems, "video": video}}}


def _extract_html(text: str) -> str | None:
    """Cut the page out of the reply, dropping a Markdown fence or remarks around it."""
    page = re.search(r"(<!doctype html|<html).*</html>", text, re.DOTALL | re.IGNORECASE)
    return page and page[0]


def _describe(preferences: Preferences) -> str:
    lines = [
        f"- Length: {LENGTHS[preferences.length]}",
        f"- Motion: {MOTIONS[preferences.motion]}",
        f"- Look: {LOOKS[preferences.look]}",
        f"- Format: {FORMATS[preferences.format]}",
        f"- Language: {LANGUAGES[preferences.language]}",
        f"- Audience: {AUDIENCES[preferences.audience]}",
        f"- Tone: {TONES[preferences.tone]}",
    ]
    if preferences.color:
        lines.append(f"- Main color: {preferences.color}, with the rest of the palette built around it")
    if note := preferences.note.strip():
        lines.append(f"- Other wishes: {note}")
    return "\n".join(lines)


def build_graph(llm, checkpointer):
    def ingest(state: State) -> dict:
        # Before the first paid call.
        check_tools()
        check_voice(state["voice"])
        texts = [documents.read(source, Path(state["project_dir"]), llm) for source in state["sources"]]
        empty = [Path(source).name for source, text in zip(state["sources"], texts) if not text.strip()]
        if empty or not texts:
            raise ValueError(f"No text found in: {', '.join(empty) or 'no documents given'}")
        parts = [f"File: {Path(source).name}\n\n{text}" for source, text in zip(state["sources"], texts)]
        # A reused thread still holds the previous run's values.
        return {"context": "\n\n".join(parts), "feedback": None, "error": None, "video": None}

    def storyboard(state: State) -> dict:
        preferences = _describe(_preferences(state))
        prompt = (
            f"<document>\n{state['context']}\n</document>\n\n"
            f"The user's preferences:\n{preferences}\n\nWrite the storyboard."
        )
        if state["voice"] == "none":
            prompt += f"\n\n{NO_VOICE}"
        if state.get("feedback"):
            prompt += (
                f"\n\nRevise this previous storyboard:\n{json.dumps(state['storyboard'], ensure_ascii=False)}"
                f"\n\nThe user's feedback, which wins over the preferences:\n{state['feedback']}"
            )
        structured = llm.with_structured_output(Storyboard, method="json_schema")
        try:
            result = structured.invoke([SystemMessage(STORYBOARD_PROMPT), HumanMessage(prompt)])
        except ModelRefusalError as e:
            if not state.get("feedback"):
                raise
            # Back to the review, or the thread would repeat the refused feedback forever.
            return {"feedback": None, "error": f"The model refused this revision: {e}"}
        return {"storyboard": result.model_dump(), "feedback": None}

    def build_scene(job: SceneJob) -> Command[Literal["preview_scene"]]:
        index, html = job["index"], job["html"]
        duration = job["storyboard"]["scenes"][index]["duration"]
        width, height = SIZES[job["format"]]
        task = (
            f"Storyboard:\n{json.dumps(job['storyboard'], ensure_ascii=False)}\n\n"
            f"Build the scene at index {index} (counted from 0). It lasts {duration} seconds."
            f" The frame is {width}x{height} pixels."
        )
        change = f"\n\nChange the current HTML according to the user's feedback:\n{job['feedback']}"
        problems = found = job["problems"]
        for _ in range(1 + MAX_FIXES):
            prompt = task + (change if job["feedback"] else "")
            if html:
                prompt += f"\n\nCurrent HTML:\n{html}"
            if problems:
                prompt += "\n\nFix these problems:\n" + "\n".join(f"- {p}" for p in problems)
            reply = llm.invoke([SystemMessage(SCENE_PROMPT), HumanMessage(prompt)])
            stop = reply.response_metadata.get("stop_reason")
            page = _extract_html(reply.text)
            if stop in ("refusal", "max_tokens") or not page:
                # An unusable reply must not replace HTML that exists, nor hide what is wrong with it.
                problems = [f"The model's reply was not usable (stop_reason: {stop})", *found]
                continue
            html = page
            # Otherwise "20% bigger" would be applied again with every fix.
            change = f"\n\nThe current HTML already includes this feedback, keep it:\n{job['feedback']}"
            problems = found = check_scene(html, duration, job["format"])
            if not problems:
                break
        scene = {"html": html, "problems": problems, "video": job["video"]}
        # A separate node, so that the paid HTML is saved before anything can go wrong with rendering.
        preview = {"project_dir": job["project_dir"], "format": job["format"], "index": index, "audio": job["audio"], **scene}
        return Command(goto=Send("preview_scene", preview), update={"scenes": {index: scene}})

    graph = StateGraph(State)
    graph.add_node("ingest", ingest)
    graph.add_node(
        "storyboard",
        storyboard,
        retry_policy=RetryPolicy(max_attempts=2, retry_on=(OutputParserException, ValidationError)),
    )
    graph.add_node("review_storyboard", review_storyboard)
    graph.add_node("narrate", narrate)
    graph.add_node("build_scene", build_scene, input_schema=SceneJob)
    graph.add_node("preview_scene", preview_scene, input_schema=PreviewJob)
    graph.add_node("review_scenes", review_scenes)
    graph.add_node("render", render)
    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "storyboard")
    graph.add_edge("storyboard", "review_storyboard")
    graph.add_edge("preview_scene", "review_scenes")
    return graph.compile(checkpointer=checkpointer).with_config(max_concurrency=4)
