"""Serve the local Audio Arena (Voxtral-Mini-3B + Gemma-3n-E4B + Kokoro-82M) backed by a Modal L40S GPU."""

import base64
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading
from time import perf_counter
import traceback

import modal


ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "demo/whisper_agent.html"
DEFAULT_PORT = 8766
SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 30
MAX_HISTORY_TURNS = 6
MAX_AUDIO_BYTES = 12 * 1024 * 1024
MAX_REQUEST_BYTES = 4 * ((MAX_AUDIO_BYTES + 2) // 3) + 512 * 1024
MAX_SYSTEM_PROMPT_CHARS = 4096
DEFAULT_TTS_MODEL = "kokoro-82m"
DEFAULT_TTS_VOICE = "af_heart"  # Kokoro Grade-A warm female voice

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise voice assistant. "
    "Answer the spoken request directly in a few natural sentences."
)
EMOTION_LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad")
EMOTION_TTS_SPEED = {
    "angry": 0.94,
    "sad": 0.90,
    "fear": 0.93,
    "disgust": 0.96,
    "happy": 1.05,
    "neutral": 1.00,
}

MODEL_SPECS = {
    "voxtral": {
        "id": "voxtral",
        "label": "Voxtral Mini 3B",
        "repo_id": "mistralai/Voxtral-Mini-3B-2507",
    },
    "gemma3n": {
        "id": "gemma3n",
        "label": "Gemma 3n E4B",
        "repo_id": "unsloth/gemma-3n-E4B-it",
    },
}
MODEL_OPTIONS = [{"id": spec["id"], "label": spec["label"]} for spec in MODEL_SPECS.values()]
DEFAULT_MODEL_ID = "voxtral"

GPU = os.environ.get("GPT_HEAR_ARENA_GPU", "L40S")

app = modal.App("gpt-hear-audio-arena")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "espeak-ng")
    .pip_install(
        "torch==2.7.1",
        "torchaudio==2.7.1",
        "transformers>=4.54.0",
        "accelerate",
        "mistral-common[audio]",
        "timm",
        "librosa",
        "soundfile",
        "numpy",
        "kokoro>=0.9.4",
    )
    .env({"HF_HOME": "/models/huggingface"})
)


def _decode_to_wav_file(
    audio_bytes: bytes,
    out_path: Path,
    max_audio_seconds: int = MAX_AUDIO_SECONDS,
) -> Path:
    """Decode uploaded webm/wav/mp3/etc. bytes into a 16 kHz mono PCM16 WAV file via ffmpeg."""
    import soundfile as sf

    upload_path = out_path.with_suffix(".upload")
    upload_path.write_bytes(audio_bytes)
    try:
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error",
                "-protocol_whitelist", "file,pipe",
                "-format_whitelist",
                "wav,matroska,webm,mp3,mov,mp4,m4a,3gp,3g2,mj2,ogg,flac,aac,aiff",
                "-i", str(upload_path),
                "-map", "0:a:0",
                "-t", str(max_audio_seconds + 0.1),
                "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-c:a", "pcm_s16le",
                "-y", str(out_path),
            ],
            capture_output=True,
            timeout=15,
            check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Could not decode that audio. Try another recording or audio file.") from exc
    finally:
        upload_path.unlink(missing_ok=True)

    if not out_path.is_file() or out_path.stat().st_size <= 44:
        raise ValueError("The recording contains no audio.")

    info = sf.info(str(out_path))
    if info.frames <= 0:
        raise ValueError("The recording contains no audio.")
    if info.duration > max_audio_seconds + 0.05:
        raise ValueError(f"Use a recording of {max_audio_seconds} seconds or less.")
    return out_path


@app.cls(
    image=image,
    gpu=GPU,
    timeout=300,
    max_containers=1,
    scaledown_window=300,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={
        "/models": modal.Volume.from_name("gpt-hear-model-cache", create_if_missing=True),
    },
)
@modal.concurrent(max_inputs=8)
class AudioArenaWorker:
    @modal.enter()
    def load(self):
        from kokoro import KPipeline

        self._model_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._models: dict[str, dict] = {}

        self.tts = KPipeline(lang_code="a", device="cuda")
        # Prime voice tensor so first live sentence is instant
        for _, _, _ in self.tts("Hi.", voice=DEFAULT_TTS_VOICE, speed=1.0):
            break
        print(
            f"AudioArenaWorker + Kokoro-82M loaded: voice={DEFAULT_TTS_VOICE} gpu={GPU} "
            f"(models lazy-loaded on demand: {', '.join(MODEL_SPECS.keys())})",
            flush=True,
        )

    def _get_model_bundle(self, model_id: str) -> dict:
        if model_id in self._models:
            return self._models[model_id]

        import torch
        from transformers import AutoProcessor

        spec = MODEL_SPECS[model_id]
        repo_id = spec["repo_id"]
        t0 = perf_counter()
        print(f"Loading {model_id} ({repo_id}) onto CUDA...", flush=True)

        processor = AutoProcessor.from_pretrained(repo_id)
        if model_id == "voxtral":
            from transformers import VoxtralForConditionalGeneration

            model = VoxtralForConditionalGeneration.from_pretrained(
                repo_id,
                torch_dtype=torch.bfloat16,
                device_map="cuda",
            ).eval()
        elif model_id == "gemma3n":
            from transformers import Gemma3nForConditionalGeneration

            model = Gemma3nForConditionalGeneration.from_pretrained(
                repo_id,
                torch_dtype=torch.bfloat16,
                device_map="cuda",
                attn_implementation="sdpa",
            ).eval()
        else:
            raise ValueError(f"Unsupported model: {model_id!r}")

        model.requires_grad_(False)
        tokenizer = getattr(processor, "tokenizer", processor)

        emotion_token_ids: list[int] = []
        for label in EMOTION_LABELS:
            ids = tokenizer.encode(label, add_special_tokens=False)
            if ids:
                emotion_token_ids.append(int(ids[0]))
        emotion_id_tensor = (
            torch.tensor(emotion_token_ids, device=model.device, dtype=torch.long)
            if len(emotion_token_ids) == len(EMOTION_LABELS)
            else None
        )

        bundle = {
            "id": model_id,
            "repo_id": repo_id,
            "model": model,
            "processor": processor,
            "tokenizer": tokenizer,
            "emotion_id_tensor": emotion_id_tensor,
        }
        self._models[model_id] = bundle
        print(
            f"Loaded {model_id} ({repo_id}) in {perf_counter() - t0:.1f}s "
            f"(cached models: {list(self._models.keys())})",
            flush=True,
        )
        return bundle

    def _audio_item(self, model_id: str, wav_path: Path) -> dict:
        if model_id == "voxtral":
            return {"type": "audio", "path": str(wav_path)}
        return {"type": "audio", "audio": str(wav_path)}

    def _build_messages(
        self,
        model_id: str,
        wav_paths: list[Path],
        history: list[dict],
        mode: str,
        system_prompt: str,
    ) -> list[dict]:
        if mode == "transcribe":
            return [
                {
                    "role": "user",
                    "content": [
                        self._audio_item(model_id, wav_paths[-1]),
                        {
                            "type": "text",
                            "text": "Transcribe this audio verbatim. Output only the transcript.",
                        },
                    ],
                }
            ]

        if mode == "emotion":
            return [
                {
                    "role": "user",
                    "content": [
                        self._audio_item(model_id, wav_paths[-1]),
                        {
                            "type": "text",
                            "text": (
                                "What emotion is the speaker expressing? "
                                "Answer with one word: angry, disgust, fear, happy, neutral, or sad."
                            ),
                        },
                    ],
                }
            ]

        sys_text = (system_prompt or "").strip() or DEFAULT_SYSTEM_PROMPT
        messages: list[dict] = []
        if model_id == "voxtral":
            # Voxtral's Tekken tokenizer (< v13) forbids a separate system message alongside audio;
            # fold instructions into the first user turn instead.
            for idx, (prev_wav, turn) in enumerate(zip(wav_paths[:-1], history, strict=True)):
                content = [self._audio_item(model_id, prev_wav)]
                if idx == 0:
                    content.append({"type": "text", "text": f"{sys_text}"})
                messages.append({"role": "user", "content": content})
                messages.append({"role": "assistant", "content": turn["answer"]})
            last_content = [self._audio_item(model_id, wav_paths[-1])]
            if not history:
                last_content.append({"type": "text", "text": f"{sys_text}"})
            messages.append({"role": "user", "content": last_content})
        else:
            messages.append({"role": "system", "content": [{"type": "text", "text": sys_text}]})
            for prev_wav, turn in zip(wav_paths[:-1], history, strict=True):
                messages.append({"role": "user", "content": [self._audio_item(model_id, prev_wav)]})
                messages.append(
                    {"role": "assistant", "content": [{"type": "text", "text": turn["answer"]}]}
                )
            messages.append({"role": "user", "content": [self._audio_item(model_id, wav_paths[-1])]})
        return messages

    def _prepare_inputs(self, bundle: dict, messages: list[dict]):
        processor = bundle["processor"]
        model = bundle["model"]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        return inputs.to(model.device, dtype=model.dtype)

    def _probe_emotion(self, bundle: dict, model_id: str, wav_path: Path) -> dict:
        """Fast single-forward-pass 6-class emotion probe with safe neutral fallback."""
        import torch

        fallback = {
            "label": "neutral",
            "scores": {label: (1.0 if label == "neutral" else 0.0) for label in EMOTION_LABELS},
        }
        emo_ids = bundle.get("emotion_id_tensor")
        if emo_ids is None:
            return fallback

        try:
            emo_messages = self._build_messages(
                model_id=model_id,
                wav_paths=[wav_path],
                history=[],
                mode="emotion",
                system_prompt="",
            )
            emo_inputs = self._prepare_inputs(bundle, emo_messages)
            model = bundle["model"]
            with torch.inference_mode():
                out = model(**emo_inputs, use_cache=False)
                last_logits = out.logits[:, -1, :]
                emo_logits = last_logits[0, emo_ids].float()
                probs = torch.softmax(emo_logits, dim=-1).tolist()

            scores = {
                label: round(float(prob), 4)
                for label, prob in zip(EMOTION_LABELS, probs, strict=True)
            }
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            return {"label": EMOTION_LABELS[best_idx], "scores": scores}
        except Exception as exc:
            print(f"Emotion probe fallback for {model_id}: {exc}", flush=True)
            return fallback

    @modal.method()
    def warm_up(self) -> dict:
        return {
            "status": "ready",
            "gpu": GPU,
            "models": MODEL_OPTIONS,
            "default_model": DEFAULT_MODEL_ID,
            "loaded_models": list(self._models.keys()),
            "tts_model": DEFAULT_TTS_MODEL,
            "tts_voice": DEFAULT_TTS_VOICE,
        }

    @modal.method()
    def synthesize_tts(self, text: str, emotion: str = "neutral", voice: str = "") -> bytes:
        import io
        import numpy as np
        import soundfile as sf

        clean = (text or "").strip()
        if not clean:
            raise ValueError("TTS text cannot be empty.")
        v = (voice or DEFAULT_TTS_VOICE).strip()
        emo = (emotion or "neutral").strip().lower()
        speed = EMOTION_TTS_SPEED.get(emo, 1.0)

        with self._tts_lock:
            chunks = []
            for _, _, audio in self.tts(clean, voice=v, speed=speed):
                if audio is not None and len(audio) > 0:
                    chunks.append(np.asarray(audio, dtype=np.float32))
        if not chunks:
            raise RuntimeError("Kokoro TTS produced no audio.")
        wav = np.concatenate(chunks)
        buf = io.BytesIO()
        sf.write(buf, wav, 24000, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    @modal.method(is_generator=True)
    def stream(
        self,
        audio: bytes,
        mode: str,
        history: list[dict],
        system_prompt: str,
        detect_emotion: bool,
        model: str = DEFAULT_MODEL_ID,
        max_new_tokens: int = 256,
    ):
        import torch
        from transformers import TextIteratorStreamer

        try:
            if mode not in {"conversation", "transcribe", "emotion"}:
                raise ValueError("Mode must be 'conversation', 'transcribe', or 'emotion'.")
            model_id = (model or DEFAULT_MODEL_ID).strip()
            if model_id not in MODEL_SPECS:
                raise ValueError(f"Unsupported model: {model_id!r}")

            history = history or []
            t_start = perf_counter()

            with self._model_lock:
                bundle = self._get_model_bundle(model_id)
                hf_model = bundle["model"]
                tokenizer = bundle["tokenizer"]

                with TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    clips = (
                        [turn["audio"] for turn in history] + [audio]
                        if mode == "conversation" and history
                        else [audio]
                    )
                    wav_paths = [
                        _decode_to_wav_file(clip, tmp / f"clip_{idx}.wav", MAX_AUDIO_SECONDS)
                        for idx, clip in enumerate(clips)
                    ]
                    current_wav = wav_paths[-1]

                    if mode == "emotion":
                        t_emo = perf_counter()
                        emo = self._probe_emotion(bundle, model_id, current_wav)
                        emo_ms = round((perf_counter() - t_emo) * 1000)
                        yield {
                            "type": "emotion",
                            "label": emo["label"],
                            "scores": emo["scores"],
                            "elapsed_ms": emo_ms,
                        }
                        total_ms = round((perf_counter() - t_start) * 1000)
                        yield {
                            "type": "done",
                            "text": emo["label"],
                            "ttft_ms": total_ms,
                            "total_ms": total_ms,
                            "tokens": 1,
                            "tokens_per_s": round(1000.0 / max(total_ms, 1), 2),
                        }
                        return

                    if mode == "conversation":
                        if detect_emotion:
                            t_emo = perf_counter()
                            emo = self._probe_emotion(bundle, model_id, current_wav)
                            emo_ms = round((perf_counter() - t_emo) * 1000)
                            yield {
                                "type": "emotion",
                                "label": emo["label"],
                                "scores": emo["scores"],
                                "elapsed_ms": emo_ms,
                            }
                        else:
                            yield {
                                "type": "emotion",
                                "label": "neutral",
                                "scores": {"neutral": 1.0},
                                "elapsed_ms": 0,
                            }

                    messages = self._build_messages(
                        model_id=model_id,
                        wav_paths=wav_paths,
                        history=history if mode == "conversation" else [],
                        mode=mode,
                        system_prompt=system_prompt,
                    )
                    inputs = self._prepare_inputs(bundle, messages)

                streamer = TextIteratorStreamer(
                    tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                )
                gen_error: list[BaseException] = []

                def _generate():
                    try:
                        with torch.inference_mode():
                            hf_model.generate(
                                **inputs,
                                do_sample=False,
                                max_new_tokens=max_new_tokens,
                                use_cache=True,
                                streamer=streamer,
                            )
                    except BaseException as exc:
                        gen_error.append(exc)
                        streamer.end()

                t_gen_start = perf_counter()
                thread = threading.Thread(target=_generate, daemon=True)
                thread.start()

                ttft_ms: int | None = None
                chunks: list[str] = []
                for chunk in streamer:
                    if not chunk:
                        continue
                    if ttft_ms is None:
                        ttft_ms = round((perf_counter() - t_start) * 1000)
                    chunks.append(chunk)
                    yield {"type": "token", "text": chunk}

                thread.join()
                if gen_error:
                    raise gen_error[0]

                full_text = "".join(chunks).strip()
                num_tokens = len(tokenizer.encode(full_text, add_special_tokens=False)) if full_text else 0
                total_ms = round((perf_counter() - t_start) * 1000)
                gen_s = max(perf_counter() - t_gen_start, 1e-6)
                yield {
                    "type": "done",
                    "text": full_text,
                    "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                    "total_ms": total_ms,
                    "tokens": num_tokens,
                    "tokens_per_s": round(num_tokens / gen_s, 2),
                }
        except Exception as exc:
            traceback.print_exc()
            yield {"type": "error", "message": str(exc)}


def parse_chat_request(body: bytes):
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")

    mode = payload.get("mode", "conversation")
    if mode not in ("conversation", "transcribe", "emotion"):
        raise ValueError("Choose conversation, transcribe, or emotion mode.")

    model_id = payload.get("model") or DEFAULT_MODEL_ID
    if not isinstance(model_id, str) or model_id not in MODEL_SPECS:
        valid = ", ".join(MODEL_SPECS.keys())
        raise ValueError(f"Unsupported model {model_id!r}. Choose one of: {valid}.")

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

    return audio, mode, history, system_prompt, detect_emotion, model_id


def create_server(port: int, stream_fn, tts_fn, tts_model_name: str, state: dict):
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
                        "checkpoint": "Audio Arena",
                        "gpu": GPU,
                        "max_audio_bytes": MAX_AUDIO_BYTES,
                        "max_audio_seconds": MAX_AUDIO_SECONDS,
                        "max_history_turns": MAX_HISTORY_TURNS,
                        "ready": bool(state.get("ready", False)),
                        "tts_ready": bool(state.get("tts_ready", False)),
                        "tts_provider": "kokoro",
                        "tts_model": tts_model_name,
                        "models": MODEL_OPTIONS,
                        "default_model": DEFAULT_MODEL_ID,
                    },
                )
            elif path == "/favicon.ico":
                self.send_data(204, "image/x-icon", b"")
            else:
                self.send_json(404, {"error": "Page not found."})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in ("/api/chat", "/api/tts"):
                self.send_json(404, {"error": "Page not found."})
                return

            allowed_hosts = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
            host = self.headers.get("Host")
            if host not in allowed_hosts or self.headers.get("Origin", f"http://{host}") != f"http://{host}":
                self.send_json(403, {"error": "Open the demo at its localhost address."})
                return

            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "Expected a JSON request."})
                return

            if path == "/api/tts":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 65536:
                        self.send_json(413, {"error": "TTS text request is too large."})
                        return
                    payload = json.loads(self.rfile.read(length))
                    text = str(payload.get("text", "")).strip()
                    emotion = str(payload.get("emotion", "neutral")).strip().lower()
                    voice = str(payload.get("voice", "")).strip()
                    if not text:
                        self.send_json(400, {"error": "TTS text cannot be empty."})
                        return
                    audio_bytes = tts_fn(text, emotion=emotion, voice=voice)
                    if not state.get("tts_ready"):
                        state["tts_ready"] = True
                except ValueError as exc:
                    self.send_json(400, {"error": str(exc)})
                    return
                except Exception as exc:
                    self.send_json(502, {"error": str(exc)})
                    return
                self.send_data(200, "audio/wav", audio_bytes)
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    self.send_json(413, {"error": "The audio clip can be at most 12 MiB."})
                    return
                audio, mode, history, system_prompt, detect_emotion, model_id = parse_chat_request(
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
                for event in stream_fn(audio, mode, history, system_prompt, detect_emotion, model=model_id):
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
def main(port: int = DEFAULT_PORT):
    worker = AudioArenaWorker()
    state = {"ready": False, "tts_ready": False}

    def _warm_up_arena():
        try:
            info = worker.warm_up.remote()
            state["ready"] = True
            state["tts_ready"] = True
            models_str = ", ".join(m["label"] for m in info.get("models", MODEL_OPTIONS))
            print(
                f"Modal GPU Audio Arena ready (models=[{models_str}], "
                f"tts={info.get('tts_model')}/{info.get('tts_voice')}, gpu={GPU}).",
                flush=True,
            )
        except Exception:
            traceback.print_exc()

    with create_server(
        port,
        worker.stream.remote_gen,
        worker.synthesize_tts.remote,
        DEFAULT_TTS_MODEL,
        state,
    ) as server:
        print(f"Open http://127.0.0.1:{server.server_port} to use the Audio Arena.", flush=True)
        threading.Thread(target=_warm_up_arena, daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
