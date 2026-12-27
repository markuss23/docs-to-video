"""Turn HTML scenes into an MP4.

Scene contract: the page loads /gsap.min.js and sets `window.timeline` to a paused
GSAP timeline. All motion must come from it (or CSS animations), never from
requestAnimationFrame or timers, because frames are captured by seeking.
"""

import multiprocessing
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

SIZES = {"wide": (1920, 1080), "tall": (1080, 1920), "square": (1080, 1080)}
FPS = 30
MAX_SCENE_SECONDS = 60
VOICE_DELAY = 0.3  # seconds of silence before the voice starts
CHECK_SECONDS = 60
# shortcut: one fixed limit for any scene length, raise it if heavy scenes render below 2 fps
RENDER_SECONDS = 300
STATIC = Path(__file__).parent / "scene_static"
ORIGIN = "http://scene.local"
# Scene code is model-written from untrusted documents: no network at all.
CSP = "default-src 'self' 'unsafe-inline' data:; connect-src 'none'"
# CSP and request routing do not cover WebRTC: allow it no UDP, and send its TCP to a dead proxy.
NO_WEBRTC = {
    "args": ["--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
    "proxy": {"server": "http://127.0.0.1:9"},
}

# suppressEvents=false, otherwise onUpdate callbacks (e.g. counters) do not run.
SEEK = """t => {
  window.timeline.seek(t, false);
  for (const a of document.getAnimations()) { a.pause(); a.currentTime = t * 1000; }
}"""

FIND_CLIPPED = """([w, h]) => {
  const found = {};
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let i = 0; walker.nextNode(); i++) {
    const node = walker.currentNode, el = node.parentElement;
    const text = node.textContent.trim();
    if (!text || el.closest('script, style')) continue;
    const range = document.createRange();
    range.selectNodeContents(node);
    const r = range.getBoundingClientRect();
    if (!r.width) continue;
    let box = {left: 0, top: 0, right: w, bottom: h};
    let position = 'static';
    for (let p = el; p && p !== document.body; p = p.parentElement) {
      const s = getComputedStyle(p);
      // Only a containing block clips positioned descendants.
      if (s.transform === 'none' &&
          (position === 'fixed' || position === 'absolute' && s.position === 'static')) continue;
      position = s.position;
      if (s.overflow === 'visible') continue;
      const b = p.getBoundingClientRect();
      box = {left: Math.max(box.left, b.left), top: Math.max(box.top, b.top),
             right: Math.min(box.right, b.right), bottom: Math.min(box.bottom, b.bottom)};
    }
    // Line boxes are taller than glyphs, so allow some vertical slack.
    const slack = parseFloat(getComputedStyle(el).fontSize) * 0.25;
    if (r.left < box.left - 1 || r.right > box.right + 1 ||
        r.top < box.top - slack || r.bottom > box.bottom + slack) found[i] = text.slice(0, 80);
  }
  return found;
}"""


class SceneError(Exception):
    """The scene itself is at fault, so changing its HTML can help."""


def _child(sender, work, args):
    try:
        result = (True, work(*args))
    except SceneError as e:
        result = (False, e)
    except Exception as e:
        result = (False, RuntimeError(f"{type(e).__name__}: {e}"))
    sender.send(result)


def _with_deadline(seconds: float, work, *args):
    """Run work(*args) in a process: Playwright cannot interrupt a scene stuck in its own JS."""
    spawn = multiprocessing.get_context("spawn")
    receiver, sender = spawn.Pipe(duplex=False)
    process = spawn.Process(target=_child, args=(sender, work, args), daemon=True)
    process.start()
    sender.close()
    try:
        if not receiver.poll(seconds):
            process.kill()
            raise SceneError(f"Scene did not finish within {seconds} s, it may contain an endless loop")
        try:
            ok, value = receiver.recv()
        except EOFError:
            raise RuntimeError("Browser process died") from None
    finally:
        process.join()
        receiver.close()
    if not ok:
        raise value
    return value


@contextmanager
def _open_scene(html: str, format: str = "wide"):
    """Yield (page, duration, problems); problems keeps filling while the page is open."""
    problems: list[str] = []

    def serve(route):
        url = route.request.url
        name = url.removeprefix(ORIGIN + "/")
        if url == ORIGIN + "/":
            route.fulfill(
                body=html.encode(errors="replace"),
                content_type="text/html; charset=utf-8",
                headers={"Content-Security-Policy": CSP},
            )
        elif url.startswith(ORIGIN) and name in {p.name for p in STATIC.iterdir()}:
            route.fulfill(path=STATIC / name)
        elif name == "favicon.ico":
            route.fulfill(status=204)
        else:
            problems.append(f"Blocked request: {url}")
            route.abort()

    with sync_playwright() as p:
        browser = p.chromium.launch(chromium_sandbox=True, **NO_WEBRTC)
        try:
            width, height = SIZES[format]
            context = browser.new_context(viewport={"width": width, "height": height})
            context.route("**/*", serve)
            page = context.new_page()
            page.on("pageerror", lambda e: problems.append(f"JS error: {e.message}"))
            page.on(
                "console",
                lambda m: problems.append(f"Console error: {m.text}") if m.type == "error" else None,
            )
            try:
                page.goto(ORIGIN + "/")
                page.evaluate("async () => { await document.fonts.ready }")
                duration = page.evaluate("window.timeline ? window.timeline.pause().duration() : null")
                if duration is None:
                    raise SceneError("; ".join([*problems, "window.timeline is not set"]))
                if not isinstance(duration, (int, float)) or not 0 < duration <= MAX_SCENE_SECONDS:
                    raise SceneError(f"Timeline lasts {duration} s, allowed is 0-{MAX_SCENE_SECONDS} s")
                yield page, duration, problems
            except PlaywrightError as e:
                raise SceneError("; ".join([*problems, e.message])) from e
        finally:
            browser.close()


def _launch_browser() -> None:
    with sync_playwright() as p:
        p.chromium.launch(chromium_sandbox=True, **NO_WEBRTC).close()


def check_tools() -> None:
    """Raise RuntimeError when ffmpeg or Chromium is missing."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed or not on PATH")
    _with_deadline(CHECK_SECONDS, _launch_browser)


def check_scene(html: str, duration: float, format: str = "wide") -> list[str]:
    """Return problems for the model to fix; an empty list means the scene is fine."""
    try:
        return _with_deadline(CHECK_SECONDS, _check, html, duration, format)
    except SceneError as e:
        return [str(e)]


def _check(html: str, duration: float, format: str) -> list[str]:
    with _open_scene(html, format) as (page, actual, problems):
        if abs(actual - duration) > 0.1:
            problems.append(f"Timeline lasts {actual:.2f} s, expected {duration:.2f} s")
        page.evaluate(SEEK, 0)
        # Text may fly in or out, so report only what is clipped at every sample.
        # Keyed by text node: the text of a counter differs in every sample.
        clipped = None
        for i in range(1, 10):
            page.evaluate(SEEK, actual * i / 10)
            now = page.evaluate(FIND_CLIPPED, SIZES[format])
            clipped = now if clipped is None else {k: t for k, t in clipped.items() if k in now}
        page.evaluate(SEEK, (_frame_count(actual) - 1) / FPS)
        problems += [f"Text never fully visible: {t!r}" for t in clipped.values()]
        return list(dict.fromkeys(problems))


def _frame_count(duration: float) -> int:
    return max(1, round(duration * FPS))


def render_scene(html: str, out: Path, audio: Path | None = None, format: str = "wide") -> None:
    """Render one scene to MP4, with the voice or silence as sound."""
    _with_deadline(RENDER_SECONDS, _render, html, out, audio, format)


def _render(html: str, out: Path, audio: Path | None, format: str) -> None:
    with _open_scene(html, format) as (page, duration, _):
        frames = _frame_count(duration)
        sound = ["-i", str(audio)] if audio else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        delay = f"adelay={VOICE_DELAY * 1000:.0f}:all=1," if audio else ""
        ffmpeg = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", str(FPS), "-i", "-", *sound,
                # JPEG is full-range BT.601; HD players expect limited-range BT.709.
                "-vf", "scale=in_range=pc:in_color_matrix=bt601:out_range=tv:out_color_matrix=bt709,format=yuv420p",
                "-af", f"{delay}aresample=48000,aformat=channel_layouts=stereo,apad,atrim=duration={frames / FPS}",
                "-c:a", "aac", "-b:a", "192k",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart", str(out),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            for i in range(frames):
                page.evaluate(SEEK, i / FPS)
                ffmpeg.stdin.write(page.screenshot(type="jpeg", quality=95))
        except BrokenPipeError:
            pass  # ffmpeg died; its stderr below says why
        except BaseException:
            ffmpeg.kill()
            ffmpeg.wait()
            raise
        _, err = ffmpeg.communicate()
        if ffmpeg.returncode:
            raise RuntimeError(f"ffmpeg failed: {err.decode()}")


def _picture_seconds(part: Path) -> float:
    frames = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=nb_frames",
         "-of", "csv=p=0", str(part)],
        check=True, capture_output=True, text=True,
    ).stdout
    return int(frames.strip().strip(",")) / FPS


def join_parts(parts: list[Path], out: Path) -> None:
    """Join scene MP4s made by render_scene without encoding the picture again."""
    # AAC tracks are a bit longer than the picture. Cut each to it, or sound and picture drift apart.
    durations = [_picture_seconds(part) for part in parts]
    cuts = [f"[{i}:a]apad,atrim=duration={d},asetpts=N/SR/TB[a{i}];" for i, d in enumerate(durations, 1)]
    labels = "".join(f"[a{i}]" for i in range(1, len(parts) + 1))
    sound = f"{''.join(cuts)}{labels}concat=n={len(parts)}:v=0:a=1[a]"
    inputs = [arg for part in parts for arg in ("-i", str(part))]
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as listing:
        for part, duration in zip(parts, durations):
            quoted = str(part.resolve()).replace("'", "'\\''")
            listing.write(f"file '{quoted}'\nduration {duration}\n")
        listing.flush()
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing.name, *inputs,
             "-filter_complex", sound, "-map", "0:v", "-map", "[a]",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)],
            check=True,
        )
