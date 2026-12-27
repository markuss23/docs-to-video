import base64
import importlib.util
import itertools
import wave
from pathlib import Path
from typing import get_args

import pytest
from langchain_core.exceptions import ModelRefusalError
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from videomaker import graph, voice
from videomaker.prompts import IMAGE_PROMPT
from videomaker.render import SceneError

SCENE = (Path(__file__).parent / "scene.html").read_text()
CONFIG = {"configurable": {"thread_id": "t"}}
APPROVE = {"action": "approve"}


def board(*titles, title="Board"):
    # Different durations let tests tell which scene an HTML was built for.
    scenes = [{"title": t, "text": f"{t} text", "visual": f"{t} visual", "narration": f"{t} voice", "duration": 3.0 + i}
              for i, t in enumerate(titles)]
    return {"title": title, "style": "plain", "scenes": scenes}


def page(number):
    return f"<html><p>v{number}</p></html>"


class FakeLLM:
    """Returns the given storyboards in turn and a unique HTML for every scene call."""

    def __init__(self, *boards, html=None, stop_reason="end_turn"):
        self.boards = iter(boards)
        self.html = html
        self.stop_reason = stop_reason
        self.numbers = itertools.count(1)
        self.board_prompts, self.scene_prompts = [], []

    def with_structured_output(self, schema, *, method=None, **_):
        assert schema is graph.Storyboard
        assert method == "json_schema"
        return Structured(self)

    def invoke(self, messages, *_, **__):
        self.scene_prompts.append(str(messages))
        html = self.html or page(next(self.numbers))
        return AIMessage(html, response_metadata={"stop_reason": self.stop_reason})


class Structured:
    def __init__(self, llm):
        self.llm = llm

    def invoke(self, messages, *_, **__):
        self.llm.board_prompts.append(str(messages))
        return graph.Storyboard.model_validate(next(self.llm.boards))


class Run:
    """One thread of the graph; `state` is the last output, `ask` the pending interrupt."""

    def __init__(self, llm, tmp_path, saver=None):
        self.graph = graph.build_graph(llm, saver or InMemorySaver())
        source = tmp_path / "notes.txt"
        source.write_text("Whales sleep vertically.")
        self.input = {"sources": [str(source)], "project_dir": str(tmp_path), "voice": "openai"}

    def start(self):
        return self._invoke(self.input)

    def resume(self, value):
        return self._invoke(Command(resume=value))

    def _invoke(self, value):
        self.state = self.graph.invoke(value, CONFIG)
        interrupts = self.state.get("__interrupt__")
        self.ask = interrupts[0].value if interrupts else None
        return self.ask


def fake_voice(monkeypatch, seconds=1.0, warning=None):
    def speak(text, folder, *_):
        path = folder / f"{text}.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 24000, 0, "NONE", ""))
            out.writeframes(b"\x00\x20" * int(24000 * seconds))
        return {"path": str(path), "seconds": seconds, "warning": warning}

    monkeypatch.setattr(graph, "check_voice", lambda provider: None)
    monkeypatch.setattr(graph, "speak", speak)


@pytest.fixture
def checks(monkeypatch):
    """Fake check_scene and render_scene: records checks and returns queued problems, then none."""
    calls, queue = [], []

    def check(html, duration, _format):
        calls.append((html, duration))
        return queue.pop(0) if queue else []

    monkeypatch.setattr(graph, "check_scene", check)
    monkeypatch.setattr(graph, "render_scene", lambda html, out, *_: out.write_text(html))
    monkeypatch.setattr(graph, "check_tools", lambda: None)
    fake_voice(monkeypatch)
    check.calls, check.queue = calls, queue
    return check


@pytest.fixture
def renders(monkeypatch):
    """Fake join_parts: records the HTML that fake render_scene put into each part."""
    calls = []
    monkeypatch.setattr(
        graph, "join_parts", lambda parts, out: calls.append(([p.read_text() for p in parts], Path(out)))
    )
    return calls


def test_happy_path(tmp_path, checks, renders):
    llm = FakeLLM(board("A", "B", "C"))
    run = Run(llm, tmp_path)
    assert run.start() == {"type": "storyboard", "storyboard": board("A", "B", "C"), "error": None}
    assert "Whales sleep vertically." in llm.board_prompts[0]
    assert "notes.txt" in llm.board_prompts[0]

    ask = run.resume(APPROVE)
    assert (ask["type"], ask["error"]) == ("scenes", None)
    assert [(s["index"], s["title"], s["problems"]) for s in ask["scenes"]] == [(0, "A", []), (1, "B", []), (2, "C", [])]
    htmls = [s["html"] for s in ask["scenes"]]
    assert [dict(checks.calls)[h] for h in htmls] == [3, 4, 5]
    assert all("Whales" not in p and "C visual" in p for p in llm.scene_prompts)

    assert run.resume(APPROVE) is None
    video = tmp_path / "video.mp4"
    assert renders == [(htmls, video)]
    assert run.state["video"] == str(video)


def test_revise_storyboard(tmp_path, checks):
    llm = FakeLLM(board("Old"), board("New"))
    run = Run(llm, tmp_path)
    run.start()
    ask = run.resume({"action": "revise", "feedback": "more whales"})
    assert ask == {"type": "storyboard", "storyboard": board("New"), "error": None}
    assert "Old visual" in llm.board_prompts[1] and "more whales" in llm.board_prompts[1]


def test_edit_storyboard(tmp_path, checks):
    llm = FakeLLM(board("A"))
    run = Run(llm, tmp_path)
    run.start()
    ask = run.resume({"action": "approve", "storyboard": board("X", "Y")})
    assert [s["title"] for s in ask["scenes"]] == ["X", "Y"]
    assert all("X visual" in p and "A visual" not in p for p in llm.scene_prompts)


def test_invalid_edit_keeps_storyboard(tmp_path, checks):
    run = Run(FakeLLM(board("A")), tmp_path)
    run.start()
    too_short = board("X")
    too_short["scenes"][0]["duration"] = 2
    for edited in (too_short, board()):
        ask = run.resume({"action": "approve", "storyboard": edited})
        assert (ask["type"], ask["storyboard"]) == ("storyboard", board("A"))
        assert ask["error"]
    ask = run.resume(APPROVE)
    assert (ask["type"], ask["error"], ask["scenes"][0]["title"]) == ("scenes", None, "A")


def test_scene_is_fixed(tmp_path, checks):
    checks.queue.append(["text is clipped"])
    llm = FakeLLM(board("A"))
    run = Run(llm, tmp_path)
    run.start()
    [scene] = run.resume(APPROVE)["scenes"]
    assert (scene["html"], scene["problems"]) == (page(2), [])
    assert len(llm.scene_prompts) == 2
    assert page(1) in llm.scene_prompts[1] and "text is clipped" in llm.scene_prompts[1]


def test_scene_fixes_are_limited(tmp_path, checks):
    checks.queue += [["bad"]] * 9
    llm = FakeLLM(board("A"))
    run = Run(llm, tmp_path)
    run.start()
    [scene] = run.resume(APPROVE)["scenes"]
    assert scene["problems"] == ["bad"]
    assert len(llm.scene_prompts) == 3


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_incomplete_answer_is_a_problem(tmp_path, checks, stop_reason):
    llm = FakeLLM(board("A"), stop_reason=stop_reason)
    run = Run(llm, tmp_path)
    run.start()
    assert stop_reason in " ".join(run.resume(APPROVE)["scenes"][0]["problems"])
    assert len(llm.scene_prompts) == 3


@pytest.mark.parametrize("key", [1, "1"])
def test_only_named_scene_is_rebuilt(tmp_path, checks, key):
    llm = FakeLLM(board("A", "B", "C"))
    run = Run(llm, tmp_path)
    run.start()
    before = run.resume(APPROVE)["scenes"]
    ask = run.resume({"action": "revise", "feedback": {key: "make it blue"}})
    after = ask["scenes"]
    assert (ask["type"], ask["error"]) == ("scenes", None)
    assert (after[0], after[2]) == (before[0], before[2])
    assert after[1]["html"] == page(4)
    assert len(llm.scene_prompts) == 4
    assert before[1]["html"] in llm.scene_prompts[3] and "make it blue" in llm.scene_prompts[3]


def test_bad_storyboard_action(tmp_path, checks):
    run = Run(FakeLLM(board("A")), tmp_path)
    run.start()
    ask = run.resume({"action": "nope"})
    assert ask["type"] == "storyboard" and ask["error"]


@pytest.mark.parametrize(
    "value",
    [
        {"action": "nope"},
        {"action": "revise", "feedback": {}},
        {"action": "revise", "feedback": {"0": " "}},
        {"action": "revise", "feedback": {"-1": "bigger"}},
        {"action": "revise", "feedback": {"7": "bigger"}},
        {"action": "revise", "feedback": {"x": "bigger"}},
    ],
)
def test_bad_scenes_resume(tmp_path, checks, renders, value):
    llm = FakeLLM(board("A"))
    run = Run(llm, tmp_path)
    run.start()
    scenes = run.resume(APPROVE)["scenes"]
    ask = run.resume(value)
    assert (ask["type"], ask["scenes"]) == ("scenes", scenes)
    assert ask["error"]
    assert len(llm.scene_prompts) == 1 and not renders


def test_scene_without_video_cannot_be_approved(tmp_path, checks, renders, monkeypatch):
    def broken(html, out, *_):
        raise SceneError("timeline broke")

    llm = FakeLLM(board("A", "B"))
    run = Run(llm, tmp_path)
    run.start()
    with monkeypatch.context() as patch:
        patch.setattr(graph, "render_scene", broken)
        scenes = run.resume(APPROVE)["scenes"]
    assert [(s["video"], s["problems"]) for s in scenes] == [(None, ["timeline broke"])] * 2
    ask = run.resume(APPROVE)
    assert ask["type"] == "scenes" and "1, 2" in ask["error"] and not renders
    ask = run.resume({"action": "revise", "feedback": {"0": "fix", "1": "fix"}})
    assert all(s["video"] for s in ask["scenes"])
    assert run.resume(APPROVE) is None
    assert run.state["video"] == str(tmp_path / "video.mp4")


def test_resume_from_sqlite_with_new_graph(tmp_path, checks, renders):
    db = str(tmp_path / "state.db")
    with SqliteSaver.from_conn_string(db) as saver:
        Run(FakeLLM(board("A", "B")), tmp_path, saver).start()
    with SqliteSaver.from_conn_string(db) as saver:
        ask = Run(FakeLLM(), tmp_path, saver).resume(APPROVE)
        assert [s["title"] for s in ask["scenes"]] == ["A", "B"]
    with SqliteSaver.from_conn_string(db) as saver:
        run = Run(FakeLLM(), tmp_path, saver)
        assert run.resume(APPROVE) is None
    assert renders == [([s["html"] for s in ask["scenes"]], tmp_path / "video.mp4")]


def test_real_check_and_render(tmp_path, monkeypatch):
    fake_voice(monkeypatch)
    html = SCENE.replace("duration: 2,", "duration: 3,")
    run = Run(FakeLLM(board("A"), html=f"```html\n{html}\n```"), tmp_path)
    run.start()
    [scene] = run.resume(APPROVE)["scenes"]
    assert scene["html"].strip() == html.strip()
    assert scene["problems"] == []
    assert run.resume(APPROVE) is None
    assert (tmp_path / "video.mp4").stat().st_size > 0


def test_any_source_without_text_is_an_error(tmp_path, checks):
    run = Run(FakeLLM(), tmp_path)
    empty = tmp_path / "scan.txt"
    empty.write_text(" \n")
    run.input["sources"].append(str(empty))
    with pytest.raises(ValueError, match="scan.txt"):
        run.start()


def png(tmp_path):
    path = tmp_path / "chart.PNG"
    path.write_bytes(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"))
    return str(path)


def test_image_is_described_by_the_model(tmp_path, checks):
    llm = FakeLLM(board("A"), html="Sales grew by 83 %")
    run = Run(llm, tmp_path)
    run.input["sources"].append(png(tmp_path))
    run.start()
    assert len(llm.scene_prompts) == 1  # the text file needs no call
    assert IMAGE_PROMPT in llm.scene_prompts[0].replace("\\n", "\n")
    assert "data:image/png;base64,iVBOR" in llm.scene_prompts[0]
    assert "Sales grew by 83 %" in llm.board_prompts[0] and "Whales" in llm.board_prompts[0]


@pytest.mark.parametrize("reply", [{"html": "I can't", "stop_reason": "refusal"}, {"html": " "}])
def test_unreadable_image_is_an_error(tmp_path, checks, reply):
    run = Run(FakeLLM(**reply), tmp_path)
    run.input["sources"] = [png(tmp_path)]
    with pytest.raises(Exception, match="could not read the image chart.PNG"):
        run.start()


def test_refused_revision_returns_to_review(tmp_path, checks):
    def refuse():
        yield board("A")
        raise ModelRefusalError("no")

    llm = FakeLLM()
    llm.boards = refuse()
    run = Run(llm, tmp_path)
    run.start()
    ask = run.resume({"action": "revise", "feedback": "x"})
    assert ask["storyboard"] == board("A") and "no" in ask["error"]
    assert run.resume(APPROVE)["type"] == "scenes"


def test_reply_without_html_keeps_scene_and_its_problems(tmp_path, checks):
    checks.queue += [["bad"]] * 3
    llm = FakeLLM(board("A"))
    run = Run(llm, tmp_path)
    run.start()
    [before] = run.resume(APPROVE)["scenes"]
    llm.html = "I can't make that change."
    [after] = run.resume({"action": "revise", "feedback": {"0": "20% bigger"}})["scenes"]
    assert after["html"] == before["html"]
    assert "bad" in after["problems"] and len(after["problems"]) == 2


def test_applied_feedback_is_not_requested_again(tmp_path, checks):
    llm = FakeLLM(board("A"))
    run = Run(llm, tmp_path)
    run.start()
    run.resume(APPROVE)
    checks.queue.append(["bad"])
    run.resume({"action": "revise", "feedback": {"0": "20% bigger"}})
    assert "Change the current HTML" in llm.scene_prompts[1]
    assert "already includes" in llm.scene_prompts[2] and "Change the current" not in llm.scene_prompts[2]


def test_text_with_late_non_ascii_character(tmp_path, checks):
    llm = FakeLLM(board("A"))
    run = Run(llm, tmp_path)
    Path(run.input["sources"][0]).write_text("plain text " * 1000 + "It’s done.")
    run.start()
    assert "It’s done." in llm.board_prompts[0]


def test_same_html_is_rendered_again_when_video_is_missing(tmp_path, checks, monkeypatch):
    def slow(html, out, *_):
        raise SceneError("too slow")

    run = Run(FakeLLM(board("A"), html=page(1)), tmp_path)
    run.start()
    with monkeypatch.context() as patch:
        patch.setattr(graph, "render_scene", slow)
        assert run.resume(APPROVE)["scenes"][0]["video"] is None
    [scene] = run.resume({"action": "revise", "feedback": {"0": "again"}})["scenes"]
    assert scene["video"] and scene["problems"] == []


def test_missing_ffmpeg_fails_before_paid_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    llm = FakeLLM(board("A"))
    with pytest.raises(RuntimeError, match="ffmpeg"):
        Run(llm, tmp_path).start()
    assert not llm.board_prompts


def test_scene_lasts_as_long_as_its_voice(tmp_path, checks, monkeypatch):
    fake_voice(monkeypatch, seconds=3.33, warning="It said: x")
    llm = FakeLLM(board("A", "B", "C"))
    llm_board = board("A", "B", "C")
    llm_board["scenes"][2]["narration"] = " "
    run = Run(llm, tmp_path)
    run.start()
    ask = run.resume({"action": "approve", "storyboard": llm_board})
    # 3.33 s of voice + 0.3 before + 0.5 after; B (4 s) grows too, C has no voice.
    assert sorted(duration for _, duration in checks.calls) == [4.2, 4.2, 5]
    assert [s["problems"] for s in ask["scenes"]] == [["It said: x"], ["It said: x"], []]
    # The voice warning is for the user, not for the model that writes HTML.
    run.resume({"action": "revise", "feedback": {"0": "bigger"}})
    assert "It said" not in str(llm.scene_prompts)


@pytest.mark.parametrize(("seconds", "text"), [(60, "short"), (1, "long " * 300)])
def test_too_long_narration_returns_to_review(tmp_path, checks, monkeypatch, seconds, text):
    fake_voice(monkeypatch, seconds=seconds)
    llm = FakeLLM(board("A"))
    run = Run(llm, tmp_path)
    run.start()
    edited = board("A")
    edited["scenes"][0]["narration"] = text
    ask = run.resume({"action": "approve", "storyboard": edited})
    assert (ask["type"], ask["storyboard"]) == ("storyboard", edited)
    assert "scenes: 1" in ask["error"] and not llm.scene_prompts


def test_auto_approval_finishes_alone(tmp_path, checks, renders):
    run = Run(FakeLLM(board("A", "B")), tmp_path)
    run.input["auto"] = True
    assert run.start() is None
    assert run.state["video"] and len(renders) == 1


def test_auto_approval_stops_at_a_problem(tmp_path, checks, renders):
    checks.queue[:] = [["Text is cut"]] * (1 + graph.MAX_FIXES)
    run = Run(FakeLLM(board("A")), tmp_path)
    run.input["auto"] = True
    ask = run.start()
    assert ask["type"] == "scenes" and ask["scenes"][0]["problems"] == ["Text is cut"] and not renders
    # The rebuilt scene is fine, so nobody is asked again.
    assert run.resume({"action": "revise", "feedback": {"0": "smaller text"}}) is None
    assert len(renders) == 1


def test_auto_approval_stops_at_too_long_narration(tmp_path, checks, monkeypatch):
    fake_voice(monkeypatch, seconds=60)
    run = Run(FakeLLM(board("A")), tmp_path)
    run.input["auto"] = True
    ask = run.start()
    assert ask["type"] == "storyboard" and "too long" in ask["error"]


def test_video_without_voice(tmp_path, checks, renders, monkeypatch):
    monkeypatch.setattr(graph, "speak", lambda *_: pytest.fail("paid for a voice"))
    llm = FakeLLM(board("A", "B"))  # its narrations must be ignored
    run = Run(llm, tmp_path)
    run.input["voice"] = "none"
    run.start()
    assert "has no voice-over" in llm.board_prompts[0]
    run.resume(APPROVE)
    assert "A voice" not in str(llm.scene_prompts)
    assert sorted(duration for _, duration in checks.calls) == [3, 4]
    assert run.resume(APPROVE) is None and len(renders) == 1


def test_no_package_that_sends_recordings_to_google():
    """MarkItDown uses it as soon as it is installed; without it a recording has no text, which is an error."""
    assert importlib.util.find_spec("speech_recognition") is None


def test_preferences_reach_the_storyboard(tmp_path, checks):
    llm = FakeLLM(board("A"), board("B"))
    Run(llm, tmp_path).start()  # without preferences, like projects made before they existed
    assert "60 to 180 seconds" in llm.board_prompts[0] and "Other wishes" not in llm.board_prompts[0]
    run = Run(llm, tmp_path)
    run.input["preferences"] = {"length": "long", "motion": "calm", "look": "dark", "note": " pro děti ",
                                "format": "tall", "language": "en", "audience": "experts", "tone": "sales", "color": "#ff0000"}
    run.start()
    for text in ("180 to 300 seconds", "calm: ", "dark background", "Other wishes: pro děti", "1080x1920", "English", "experts in",
                 "persuasive", "#ff0000"):
        assert text in llm.board_prompts[1]


@pytest.mark.parametrize(
    ("field", "texts"), [("length", graph.LENGTHS), ("motion", graph.MOTIONS), ("look", graph.LOOKS),
    ("format", graph.FORMATS), ("format", graph.SIZES), ("language", graph.LANGUAGES), ("audience", graph.AUDIENCES),
    ("tone", graph.TONES), ("tempo", voice.TEMPOS)]
)
def test_every_choice_has_a_text(field, texts):
    assert set(texts) == set(get_args(graph.Preferences.model_fields[field].annotation))
