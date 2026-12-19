"""Serve the local Whisper-large-v3 + Qwen3-4B streaming voice agent backed by a Modal GPU."""

import base64
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import traceback

import modal

from inference.whisper_engine import MAX_AUDIO_SECONDS, MAX_HISTORY_TURNS


ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "demo/whisper_agent.html"
DEFAULT_PORT = 8766
DEFAULT_CHECKPOINT = "993f94b4d36e/best"
MAX_AUDIO_BYTES = 12 * 1024 * 1024
MAX_REQUEST_BYTES = 4 * ((MAX_AUDIO_BYTES + 2) // 3) + 512 * 1024
MAX_SYSTEM_PROMPT_CHARS = 4096

GPU = os.environ.get("GPT_HEAR_DEMO_GPU", "L40S")

app = modal.App("gpt-hear-whisper-agent")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.7.1",
        "torchaudio==2.7.1",
        "transformers==4.51.3",
        "peft==0.15.2",
        "safetensors",
        "soundfile",
        "numpy",
    )
    .env({"HF_HOME": "/models/huggingface"})
    .add_local_python_source("inference")
)


def resolve_checkpoint_path(checkpoint: str) -> Path:
    """Resolve stage2:<path>, stage1:<path>, or bare <path> (defaults to /stage2)."""
    spec = (checkpoint or "").strip()
    if not spec:
        raise ValueError("Checkpoint path cannot be empty.")

    if spec.startswith("stage1:"):
        base = Path("/stage1")
        rel = spec[len("stage1:"):].strip()
    elif spec.startswith("stage2:"):
        base = Path("/stage2")
        rel = spec[len("stage2:"):].strip()
    else:
        base = Path("/stage2")
        rel = spec

    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
        raise ValueError(f"Invalid checkpoint path: {checkpoint!r}")

    resolved = (base / rel).resolve()
    base_resolved = base.resolve()
    if base_resolved not in resolved.parents and resolved != base_resolved:
        raise ValueError(f"Checkpoint escapes volume root: {checkpoint!r}")
    return resolved


@app.cls(
    image=image,
    gpu=GPU,
    timeout=300,
    max_containers=1,
    scaledown_window=300,
    volumes={
        "/models": modal.Volume.from_name("gpt-hear-model-cache", create_if_missing=True),
        "/stage1": modal.Volume.from_name("gpt-hear-stage1-whisper-runs", create_if_missing=True),
        "/stage2": modal.Volume.from_name("gpt-hear-stage2-whisper-runs", create_if_missing=True),
    },
)
class WhisperAgentWorker:
    checkpoint: str = modal.parameter()

    @modal.enter()
    def load(self):
        from inference.whisper_engine import WhisperAgentEngine

        path = resolve_checkpoint_path(self.checkpoint)
        if not path.exists():
            raise FileNotFoundError(
                f"Checkpoint is missing from the Modal Volume: {self.checkpoint} (resolved: {path})"
            )
        self.engine = WhisperAgentEngine(path, max_audio_seconds=MAX_AUDIO_SECONDS)
        print(
            f"WhisperAgentEngine loaded: checkpoint={self.checkpoint} "
            f"has_lora={self.engine.has_lora} gpu={GPU}",
            flush=True,
        )

    @modal.method()
    def warm_up(self) -> dict:
        return {
            "status": "ready",
            "checkpoint": self.checkpoint,
            "has_lora": self.engine.has_lora,
        }

    @modal.method(is_generator=True)
    def stream(
        self,
        audio: bytes,
        mode: str,
        history: list[dict],
        system_prompt: str,
        detect_emotion: bool,
    ):
        yield from self.engine.stream_run(
            audio=audio,
            mode=mode,
            history=history,
            system_prompt=system_prompt,
            detect_emotion=detect_emotion,
        )


def parse_chat_request(body: bytes):
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")

    mode = payload.get("mode", "conversation")
    if mode not in ("conversation", "transcribe", "emotion"):
        raise ValueError("Choose conversation, transcribe, or emotion mode.")

    audio_b64 = payload.get("audio")
    if not isinstance(audio_b64, str) or not audio_b64:
        raise ValueError("Record or choose an audio clip first.")
    try:
        audio = base64.b64decode(audio_b64, validate=True)
    except ValueError as exc:
        raise ValueError("The audio upload is invalid.") from exc
    if not 0 < len(audio) <= MAX_AUDIO_BYTES:
        raise ValueError("The audio clip can be at most 12 MiB.")

    system_prompt = payload.get("system_prompt", "")
    if system_prompt is None:
        system_prompt = ""
    if not isinstance(system_prompt, str) or len(system_prompt) > MAX_SYSTEM_PROMPT_CHARS:
        raise ValueError(f"System prompt must be a string of at most {MAX_SYSTEM_PROMPT_CHARS} characters.")

    detect_emotion = payload.get("detect_emotion", True)
    if not isinstance(detect_emotion, bool):
        raise ValueError("detect_emotion must be a boolean.")

    raw_history = payload.get("history", []) if mode == "conversation" else []
    if not isinstance(raw_history, list) or len(raw_history) > MAX_HISTORY_TURNS:
        raise ValueError(f"Send at most {MAX_HISTORY_TURNS} prior conversation turns.")

    history = []
    total_audio_bytes = len(audio)
    for turn in raw_history:
        if (
            not isinstance(turn, dict)
            or not isinstance(turn.get("audio"), str)
            or not isinstance(turn.get("answer"), str)
            or len(turn["answer"]) > 8192
        ):
            raise ValueError("The conversation history is invalid.")
        try:
            clip = base64.b64decode(turn["audio"], validate=True)
        except ValueError as exc:
            raise ValueError("The conversation history contains an invalid audio clip.") from exc
        if not clip:
            raise ValueError("The conversation history contains an empty audio clip.")
        total_audio_bytes += len(clip)
        history.append({"audio": clip, "answer": turn["answer"]})

    if total_audio_bytes > MAX_AUDIO_BYTES:
        raise ValueError("The current recording and conversation history can total at most 12 MiB.")

    return audio, mode, history, system_prompt, detect_emotion


def create_server(port: int, checkpoint_name: str, stream_fn, state: dict):
    class Handler(BaseHTTPRequestHandler):
        def send_data(self, status: int, content_type: str, data: bytes):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status: int, value: dict):
            self.send_data(status, "application/json; charset=utf-8", json.dumps(value).encode("utf-8"))

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                if not HTML_PATH.is_file():
                    self.send_json(404, {"error": f"UI file not found: {HTML_PATH}"})
                    return
                self.send_data(200, "text/html; charset=utf-8", HTML_PATH.read_bytes())
            elif path == "/api/config":
                self.send_json(
                    200,
                    {
                        "checkpoint": checkpoint_name,
                        "gpu": GPU,
                        "max_audio_bytes": MAX_AUDIO_BYTES,
                        "max_audio_seconds": MAX_AUDIO_SECONDS,
                        "max_history_turns": MAX_HISTORY_TURNS,
                        "ready": bool(state.get("ready", False)),
                    },
                )
            elif path == "/favicon.ico":
                self.send_data(204, "image/x-icon", b"")
            else:
                self.send_json(404, {"error": "Page not found."})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/api/chat":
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
                audio, mode, history, system_prompt, detect_emotion = parse_chat_request(
                    self.rfile.read(length)
                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.send_json(400, {"error": "The audio request is malformed."})
                return
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True

            try:
                for event in stream_fn(audio, mode, history, system_prompt, detect_emotion):
                    if not state.get("ready"):
                        state["ready"] = True
                    payload = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                traceback.print_exc()
                try:
                    err_event = {"type": "error", "message": f"Modal inference failed: {exc}"}
                    self.wfile.write(f"data: {json.dumps(err_event)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

    try:
        return ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE or port != DEFAULT_PORT:
            raise
        print(f"Port {DEFAULT_PORT} is busy. Choosing a free port.", flush=True)
        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


@app.local_entrypoint()
def main(checkpoint: str = DEFAULT_CHECKPOINT, port: int = DEFAULT_PORT):
    resolve_checkpoint_path(checkpoint)

    worker = WhisperAgentWorker(checkpoint=checkpoint)
    state = {"ready": False}

    def _warm_up():
        try:
            info = worker.warm_up.remote()
            state["ready"] = True
            print(
                f"Modal GPU worker ready (checkpoint={info.get('checkpoint')}, "
                f"has_lora={info.get('has_lora')}, gpu={GPU}).",
                flush=True,
            )
        except Exception:
            traceback.print_exc()

    with create_server(port, checkpoint, worker.stream.remote_gen, state) as server:
        print(f"Open http://127.0.0.1:{server.server_port} to use the Whisper voice agent.", flush=True)
        threading.Thread(target=_warm_up, daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
