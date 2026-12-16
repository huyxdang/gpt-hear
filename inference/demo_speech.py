"""Transcribe or answer audio through the FastConformer projector."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import wave

from train.stage1 import AUDIO_SLOT


SAMPLE_RATE = 16_000
SAMPLE_WIDTH = 2
MAX_HISTORY_TURNS = 6


class SpeechDemo:
    def __init__(self, model, max_audio_seconds=60):
        self.model = model
        self.max_audio_seconds = max_audio_seconds

    def _decode(self, path):
        # Decode a little past the limit so oversized clips are rejected instead of cut off.
        try:
            result = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                    "-format_whitelist", "wav,matroska,webm,mp3,mov,mp4,m4a,3gp,3g2,mj2,ogg,flac,aac,aiff",
                    "-i", str(path), "-map", "0:a:0",
                    "-t", str(self.max_audio_seconds + 0.1), "-ac", "1", "-ar", str(SAMPLE_RATE),
                    "-f", "s16le", "pipe:1",
                ],
                capture_output=True, timeout=15, check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise ValueError("Could not decode that audio. Try another recording or audio file.") from exc
        if not result.stdout:
            raise ValueError("The recording contains no audio.")
        if len(result.stdout) > self.max_audio_seconds * SAMPLE_RATE * SAMPLE_WIDTH:
            raise ValueError(f"Use a recording of {self.max_audio_seconds} seconds or less.")
        return result.stdout

    def _answer(self, clips, history):
        model = self.model
        messages = [{
            "role": "system",
            "content": "You are a conversational assistant. Answer the spoken request directly in a few sentences.",
        }]
        for turn in history:
            messages.append({"role": "user", "content": AUDIO_SLOT})
            messages.append({"role": "assistant", "content": turn["answer"]})
        messages.append({"role": "user", "content": AUDIO_SLOT})
        frames = model.audio_frames([(clip, "") for clip in clips])
        prefix = model.audio_chat_prefix(messages, frames)
        return model.generate_from_prefixes([prefix], max_new_tokens=192)[0].strip()

    def _prepare_clip(self, audio, workdir, index):
        upload = workdir / f"upload-{index}"
        upload.write_bytes(audio)
        pcm = self._decode(upload)
        path = workdir / f"clip-{index}.wav"
        with wave.open(str(path), "wb") as recording:
            recording.setparams((1, SAMPLE_WIDTH, SAMPLE_RATE, 0, "NONE", "not compressed"))
            recording.writeframes(pcm)
        return path

    def run(self, audio, mode, history):
        if mode not in {"transcribe", "conversation"}:
            raise ValueError("Choose Transcribe or Conversation mode.")
        start = perf_counter()
        transcript = answer = None
        with TemporaryDirectory() as directory, self.model.torch.inference_mode():
            workdir = Path(directory)
            path = self._prepare_clip(audio, workdir, 0)
            if mode == "conversation":
                previous = [self._prepare_clip(turn["audio"], workdir, i) for i, turn in enumerate(history, 1)]
                answer = self._answer([*previous, path], history)
            else:
                transcript = self.model.transcribe([(path, "")], max_new_tokens=256)[0].strip()

        return {"transcript": transcript, "answer": answer, "elapsed_ms": round((perf_counter() - start) * 1000)}
