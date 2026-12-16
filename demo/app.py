"""Serve the local microphone demo with inference on a Modal GPU."""

import base64
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import traceback

import modal

from inference.demo_speech import MAX_HISTORY_TURNS
from train.stage1 import training_image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PORT = 8765
MAX_AUDIO_BYTES = 12 * 1024 * 1024
MAX_AUDIO_SECONDS = 60
MAX_REQUEST_BYTES = 4 * ((MAX_AUDIO_BYTES + 2) // 3) + 256 * 1024

app = modal.App("gpt-hear-demo")
image = training_image.add_local_python_source("train", "inference")


@app.cls(
    image=image, gpu=os.environ.get("GPT_HEAR_DEMO_GPU", "L40S"), timeout=180,
    max_containers=1, scaledown_window=300,
    volumes={
        "/models": modal.Volume.from_name("gpt-hear-model-cache"),
        "/runs": modal.Volume.from_name("gpt-hear-stage1-runs"),
    },
)
class SpeechWorker:
    checkpoint: str = modal.parameter()

    @modal.enter()
    def load(self):
        from safetensors.torch import load_file

        from inference.demo_speech import SpeechDemo
        from train.stage1 import Transcriber

        path = Path("/runs") / self.checkpoint
        if not path.is_file():
            raise FileNotFoundError(f"Stage 1 checkpoint is missing from the Modal Volume: {self.checkpoint}")
        model = Transcriber()
        model.projector.load_state_dict(load_file(path))
        self.demo = SpeechDemo(model, max_audio_seconds=MAX_AUDIO_SECONDS)

    @modal.method()
    def warm_up(self):
        print("Speech model loaded.", flush=True)

    @modal.method()
    def run(self, audio: bytes, mode: str, history: list[dict]):
        return self.demo.run(audio, mode, history)


def parse_request(body):
    payload = json.loads(body)
    if not isinstance(payload, dict) or payload.get("mode") not in ("transcribe", "conversation"):
        raise ValueError("Choose Transcribe or Conversation.")
    mode = payload["mode"]
    audio = payload.get("audio")
    if not isinstance(audio, str) or not audio:
        raise ValueError("Record or choose an audio clip first.")
    try:
        audio = base64.b64decode(audio, validate=True)
    except ValueError as error:
        raise ValueError("The audio upload is invalid.") from error
    if not 0 < len(audio) <= MAX_AUDIO_BYTES:
        raise ValueError("The audio clip can be at most 12 MiB.")
    history = payload.get("history", []) if mode == "conversation" else []
    if not isinstance(history, list) or len(history) > MAX_HISTORY_TURNS:
        raise ValueError("Send at most six prior conversation turns.")
    previous = []
    total_audio_bytes = len(audio)
    for turn in history:
        if (not isinstance(turn, dict) or not isinstance(turn.get("audio"), str)
                or not isinstance(turn.get("answer"), str) or len(turn["answer"]) > 8192):
            raise ValueError("The conversation history is invalid.")
        try:
            clip = base64.b64decode(turn["audio"], validate=True)
        except ValueError as error:
            raise ValueError("The conversation history contains an invalid audio clip.") from error
        if not clip:
            raise ValueError("The conversation history contains an empty audio clip.")
        total_audio_bytes += len(clip)
        previous.append({"audio": clip, "answer": turn["answer"]})
    if total_audio_bytes > MAX_AUDIO_BYTES:
        raise ValueError("The current recording and conversation history can total at most 12 MiB.")
    return audio, mode, previous


def create_server(port, checkpoint_name, predict):
    page = (ROOT / "demo/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, value):
            self.send_data(status, "application/json", json.dumps(value).encode())

        def do_GET(self):
            if self.path == "/":
                self.send_data(200, "text/html; charset=utf-8", page)
            elif self.path == "/api/config":
                self.send_json(200, {
                    "checkpoint": checkpoint_name,
                    "max_audio_bytes": MAX_AUDIO_BYTES,
                    "max_audio_seconds": MAX_AUDIO_SECONDS,
                    "max_history_turns": MAX_HISTORY_TURNS,
                })
            elif self.path == "/favicon.ico":
                self.send_data(204, "image/x-icon", b"")
            else:
                self.send_json(404, {"error": "Page not found."})

        def do_POST(self):
            if self.path != "/api/speech":
                self.send_json(404, {"error": "Page not found."})
                return
            allowed_hosts = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
            host = self.headers.get("Host")
            if host not in allowed_hosts or self.headers.get("Origin", f"http://{host}") != f"http://{host}":
                self.send_json(403, {"error": "Open the demo at its localhost address."})
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "Expected a JSON audio request."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    self.send_json(413, {"error": "The audio clip can be at most 12 MiB."})
                    return
                request = parse_request(self.rfile.read(length))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.send_json(400, {"error": "The audio request is malformed."})
                return
            except ValueError as error:
                self.send_json(400, {"error": str(error)})
                return
            try:
                result = predict(*request)
            except ValueError as error:
                self.send_json(422, {"error": str(error)})
                return
            except Exception:
                traceback.print_exc()
                self.send_json(502, {"error": "Modal inference failed. Check the demo terminal and retry."})
                return
            self.send_json(200, result)

    try:
        return ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE or port != DEFAULT_PORT:
            raise
        print(f"Port {DEFAULT_PORT} is busy. Choosing a free port.", flush=True)
        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


@app.local_entrypoint()
def main(checkpoint: str, port: int = DEFAULT_PORT, warm_up: bool = True):
    if not re.fullmatch(r"[0-9a-f]{12}/epoch-[1-9][0-9]*\.safetensors", checkpoint):
        raise ValueError("Pass the checkpoint path from Stage 1, such as RUN_ID/epoch-1.safetensors.")

    worker = SpeechWorker(checkpoint=checkpoint)
    with create_server(port, checkpoint, worker.run.remote) as server:
        print(f"Open http://127.0.0.1:{server.server_port} to record or upload audio.", flush=True)
        if warm_up:
            worker.warm_up.spawn()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
