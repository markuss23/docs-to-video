import json
import select
import socket
import re
import subprocess
from pathlib import Path

import pytest

from videomaker import render
from videomaker.render import SceneError, check_scene, join_parts, render_scene

SCENE = (Path(__file__).parent / "scene.html").read_text()


def pixel(video: Path, second: float, x: int, y: int) -> tuple[int, ...]:
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-ss", str(second), "-i", str(video), "-frames:v", "1",
         "-vf", f"format=rgb24,crop=1:1:{x}:{y}", "-f", "rawvideo", "-"],
        check=True, capture_output=True,
    ).stdout
    return tuple(raw)


def test_render_joins_scenes_with_exact_length_and_colors(tmp_path):
    part, out = tmp_path / "part.mp4", tmp_path / "out.mp4"
    render_scene(SCENE, part)
    join_parts([part, part], out)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
         "stream=width,height,nb_read_frames,r_frame_rate", "-select_streams", "v", "-of", "json", str(out)],
        check=True, capture_output=True,
    ).stdout
    stream = json.loads(probe)["streams"][0]
    stream.pop("side_data_list", None)
    assert stream == {"width": 1920, "height": 1080, "r_frame_rate": "30/1", "nb_read_frames": "120"}
    assert pixel(out, 1.9, 20, 20) == pytest.approx((0x0B, 0x3D, 0x4F), abs=4)
    # The last bar is flat at the start of each scene and full at its end.
    assert pixel(out, 1.9, 1700, 600) == pytest.approx((0xFF, 0xB7, 0x03), abs=6)
    assert pixel(out, 2.1, 1700, 600) == pytest.approx((0x0B, 0x3D, 0x4F), abs=4)


@pytest.mark.parametrize(("format", "size"), [("tall", "1080,1920"), ("square", "1080,1080")])
def test_other_formats(tmp_path, format, size):
    out = tmp_path / "x.mp4"
    page = """<h1 style="position: absolute; left: %dpx">Ahoj</h1><script src="/gsap.min.js"></script>
        <script>window.timeline = gsap.timeline({paused: true}).to("h1", {opacity: 0.5, duration: 0.2})</script>"""
    render_scene(page % 0, out, format=format)
    shown = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                            "-select_streams", "v", str(out)], check=True, capture_output=True, text=True).stdout
    assert shown.strip().strip(",") == size
    # Fits the wide frame only.
    assert "never fully visible" in check_scene(page % 1400, 0.2, format)[0] and not check_scene(page % 1400, 0.2)


def test_check_accepts_good_scene():
    assert check_scene(SCENE, 2) == []


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("const n =", "missing(); const n =", "missing is not defined"),
        ("<h1>", '<h1 style="white-space: nowrap">' + "dlouhý text " * 20, "never fully visible"),
        ("<h1>", '<img src="https://example.com/a.png"><h1>', "example.com"),
        ("window.timeline", "window.other", "window.timeline is not set"),
        ("duration: 0.8,", "duration: 0.8, repeat: -1,", "allowed is 0-60 s"),
        ("duration: 2,", "duration: 3,", "expected 2.00 s"),
        ("window.timeline =", "window.timeline = {pause: () => ({duration: () => 'x'})}; window.t =", "Timeline lasts x s"),
        ('id="count"', 'id="count" style="position: absolute; left: 3000px"', "never fully visible"),
        ("onUpdate: () => {", "onUpdate: () => { if (n.v > 97) throw Error('late');", "late"),
    ],
)
def test_check_reports_problem(old, new, expected):
    assert expected in "; ".join(check_scene(SCENE.replace(old, new, 1), 2))


def test_render_rejects_scene_without_timeline(tmp_path):
    with pytest.raises(SceneError):
        render_scene("<p>nic</p>", tmp_path / "x.mp4")


def test_late_script_error_is_a_scene_error(tmp_path):
    late = SCENE.replace("onUpdate: () => {", "onUpdate: () => { if (n.v > 97) throw Error('late');")
    with pytest.raises(SceneError, match="late"):
        render_scene(late, tmp_path / "x.mp4")


def test_endless_loop_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "CHECK_SECONDS", 5)
    monkeypatch.setattr(render, "RENDER_SECONDS", 5)
    loop = SCENE.replace("onUpdate: () => {", "onUpdate: () => { while (n.v > 50) {}")
    assert "did not finish" in check_scene(loop, 2)[0]
    with pytest.raises(SceneError, match="did not finish"):
        render_scene(loop, tmp_path / "x.mp4")


def test_missing_browser_is_not_a_scene_problem(monkeypatch, tmp_path):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="Executable doesn't exist"):
        check_scene(SCENE, 2)


@pytest.mark.parametrize("blocked", [True, False])
def test_scene_cannot_use_webrtc(monkeypatch, blocked):
    """The unblocked run proves that the scene would really connect."""
    if not blocked:
        monkeypatch.setattr(render, "NO_WEBRTC", {})
    with socket.socket(type=socket.SOCK_DGRAM) as udp, socket.create_server(("127.0.0.1", 0)) as tcp:
        udp.bind(("127.0.0.1", 0))
        leak = SCENE.replace("const n =", f"""
            const c = new RTCPeerConnection({{iceServers: [
              {{urls: "stun:127.0.0.1:{udp.getsockname()[1]}"}},
              {{urls: "turn:127.0.0.1:{tcp.getsockname()[1]}?transport=tcp", username: "u", credential: "p"}}]}});
            c.createDataChannel("x");
            c.createOffer().then(o => c.setLocalDescription(o));
            const n =""")
        # In this process, so that the patched NO_WEBRTC applies.
        with render._open_scene(leak) as (page, _, _problems):
            page.wait_for_timeout(1500)
        reached = select.select([udp, tcp], [], [], 0)[0]
    assert len(reached) == (0 if blocked else 2)


def test_voice_stays_in_sync_after_joining(tmp_path):
    voice = tmp_path / "voice.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=d=1:r=24000", str(voice)], check=True)
    silent, spoken, out = (tmp_path / name for name in ("silent.mp4", "it's.mp4", "out.mp4"))
    render_scene(SCENE, silent)
    render_scene(SCENE, spoken, voice)
    join_parts([silent, spoken] * 5, out)
    log = subprocess.run(
        ["ffmpeg", "-i", str(out), "-af", "silencedetect=n=-40dB:d=0.2", "-f", "null", "-"],
        check=True, capture_output=True, text=True,
    ).stderr
    starts = [float(t) for t in re.findall(r"silence_end: ([\d.]+)", log)]
    # Scenes last 2 s; every second one speaks 0.3 s after its start. The end of the file also ends a silence.
    assert starts[:5] == pytest.approx([2.3, 6.3, 10.3, 14.3, 18.3], abs=0.03)
