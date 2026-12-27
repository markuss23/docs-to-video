import base64
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from websockets.sync.server import serve

from videomaker import costs, voice

SECOND = b"\x01\x02" * voice.RATE


@pytest.fixture
def server(monkeypatch):
    """Fake Realtime API: answers each connection with the next queued transcript, error or silence."""
    replies, requests = [], []

    def handle(socket):
        def send(type, **fields):
            socket.send(json.dumps({"type": type, "event_id": "e", **fields}))

        session, create = json.loads(socket.recv()), json.loads(socket.recv())
        requests.append((session, create))
        reply = replies.pop(0)
        if reply == "hang":
            socket.recv()
        elif isinstance(reply, dict):
            send(**reply)
        else:
            ids = {"response_id": "r", "item_id": "i", "output_index": 0, "content_index": 0}
            for _ in range(2):
                send("response.output_audio.delta", delta=base64.b64encode(SECOND).decode(), **ids)
            send("response.output_audio_transcript.done", transcript=reply, **ids)
            usage = {"input_tokens": 1000, "output_tokens": 3000, "output_token_details": {"audio_tokens": 2000}}
            send("response.done", response={"id": "r", "status": "completed", "usage": usage})

    with serve(handle, "127.0.0.1", 0) as ws:
        threading.Thread(target=ws.serve_forever, daemon=True).start()
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{ws.socket.getsockname()[1]}/v1")
        original = voice.OpenAI
        url = f"ws://127.0.0.1:{ws.socket.getsockname()[1]}/v1"
        monkeypatch.setattr(voice, "OpenAI", lambda: original(websocket_base_url=url))
        yield replies, requests
        ws.shutdown()


def test_exact_reading_is_saved_and_reused(server, tmp_path):
    replies, requests = server
    replies.append("koně spí ve stoje")
    spoken = voice.speak("Koně spí ve stoje.", tmp_path, "openai")
    assert (spoken["seconds"], spoken["warning"]) == (2, None)
    with wave.open(spoken["path"]) as audio:
        assert audio.readframes(audio.getnframes()) == SECOND * 2
    assert voice.speak("Koně spí ve stoje.", tmp_path, "openai") == spoken
    [(session, create)] = requests
    assert session["session"]["audio"]["output"]["voice"] == voice.VOICE
    assert "Koně spí ve stoje." in create["response"]["input"][0]["content"][0]["text"]


def test_wrong_reading_is_repeated(server, tmp_path):
    replies, requests = server
    replies += ["Jasně! Koně spí.", "Koně spí."]
    assert voice.speak("Koně spí.", tmp_path, "openai")["warning"] is None
    assert len(requests) == 2
    # Both readings are paid for: 1000 text in, 1000 text out, 2000 audio out.
    usd = pytest.approx(2 * (1000 * 0.60 + 1000 * 2.40 + 2000 * 20) / 1e6)
    expected = {"model": voice.MODEL, "input": 2000, "output": 6000, "characters": 0, "usd": usd}
    assert costs.summary(tmp_path).model_dump() == {"usd": usd, "models": [expected]}


def test_reading_that_stays_wrong_is_reported(server, tmp_path):
    replies, _ = server
    replies += ["Ahoj."] * 3 + ["Koně spí."]
    assert "Ahoj." in voice.speak("Koně spí.", tmp_path, "openai")["warning"]
    # Not reused: the next run tries again.
    assert voice.speak("Koně spí.", tmp_path, "openai")["warning"] is None


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ({"type": "error", "error": {"type": "x", "message": "no credit"}}, "no credit"),
        ({"type": "response.done", "response": {"id": "r", "status": "incomplete",
          "status_details": {"type": "incomplete", "reason": "content_filter"}}}, "content_filter"),
        ("hang", "closed before"),
    ],
)
def test_failures(server, tmp_path, monkeypatch, reply, message):
    monkeypatch.setattr(voice, "TIMEOUT_SECONDS", 1)
    server[0].append(reply)
    with pytest.raises(RuntimeError, match=message):
        voice.speak("Koně spí.", tmp_path, "openai")
    assert not list(tmp_path.iterdir())


def test_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(Exception, match="OPENAI_API_KEY"):
        voice.check_voice("openai")


@pytest.fixture
def eleven(monkeypatch):
    """Fake ElevenLabs: answers with the queued (status, body)."""
    replies, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["xi-api-key"], body))
            status, reply = replies.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(reply)

        def do_GET(self):
            requests.append((self.path, self.headers["xi-api-key"], None))
            status, reply = replies.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        monkeypatch.setenv("ELEVENLABS_API_KEY", "key")
        monkeypatch.setenv("ELEVENLABS_VOICE_ID", "my-voice")
        monkeypatch.setattr(voice, "ELEVEN_URL", f"http://127.0.0.1:{http.server_port}")
        monkeypatch.setattr(voice, "ELEVEN_VOICES_URL", f"http://127.0.0.1:{http.server_port}/voices")
        yield replies, requests
        http.shutdown()


def test_elevenlabs_voices_and_tempo(eleven, tmp_path):
    replies, requests = eleven
    replies += [(200, b'{"voices": [{"voice_id": "v1", "name": "Jana"}, {"voice_id": "v2"}]}'), (200, SECOND)]
    assert voice.list_voices("elevenlabs") == {"": "Výchozí", "v1": "Jana", "v2": "v2"}
    voice.speak("Koně spí.", tmp_path, "elevenlabs", "v1", "fast")
    path, _, body = requests[1]
    assert path.startswith("/v1?") and body["voice_settings"] == {"speed": 1.15}


def test_openai_voice_and_tempo(server, tmp_path):
    replies, requests = server
    replies += ["koně spí", "koně spí"]
    first = voice.speak("Koně spí.", tmp_path, "openai", "cedar", "slow")
    output = requests[0][0]["session"]["audio"]["output"]
    assert (output["voice"], output["speed"]) == ("cedar", 0.9)
    assert voice.speak("Koně spí.", tmp_path, "openai")["path"] != first["path"]


def test_elevenlabs(eleven, tmp_path):
    replies, requests = eleven
    replies.append((200, SECOND))
    spoken = voice.speak("Koně spí.", tmp_path, "elevenlabs")
    assert (spoken["seconds"], spoken["warning"]) == (1, None)
    assert voice.speak("Koně spí.", tmp_path, "elevenlabs") == spoken
    body = {"text": "Koně spí.", "model_id": voice.ELEVEN_MODEL}
    assert requests == [("/my-voice?output_format=pcm_24000", "key", body)]
    [model] = costs.summary(tmp_path).models
    assert (model.characters, model.usd) == (9, pytest.approx(9 * 0.08 / 1000))


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b'{"detail": {"status": "quota_exceeded", "message": "no quota"}}', "voice: no quota$"),
        (b'{"detail": [{"msg": "bad field"}]}', "bad field"),
        (b"", "401"),
    ],
)
def test_elevenlabs_error(eleven, tmp_path, body, message):
    eleven[0].append((401, body))
    with pytest.raises(RuntimeError, match=message):
        voice.speak("Koně spí.", tmp_path, "elevenlabs")
    assert not list(tmp_path.iterdir())


def test_missing_elevenlabs_key(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ELEVENLABS_API_KEY"):
        voice.check_voice("elevenlabs")
    voice.check_voice("none")


@pytest.mark.parametrize("damaged", ['{"model": "x", "inp', '{"usd": 1}', "5"])
def test_damaged_cost_line_is_skipped(tmp_path, damaged):
    costs.record(tmp_path, voice.ELEVEN_MODEL, characters=1000)
    with (tmp_path / "costs.jsonl").open("a") as out:
        out.write(damaged)
    assert costs.summary(tmp_path).usd == pytest.approx(0.08)


def test_model_without_price():
    with pytest.raises(RuntimeError, match="new-model"):
        costs.check_prices(voice.MODEL, "new-model")
