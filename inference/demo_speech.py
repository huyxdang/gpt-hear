"""Run Stage 1 transcription and answer spoken questions with the same Qwen model."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import wave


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

    def _answer(self, transcript, history):
        model = self.model
        messages = [{
            "role": "system",
            "content": "You are a conversational assistant. Answer the spoken request directly in a few sentences.",
        }]
        for turn in history[-MAX_HISTORY_TURNS:]:
            messages.append({"role": "user", "content": turn["question"]})
            messages.append({"role": "assistant", "content": turn["answer"]})
        messages.append({"role": "user", "content": transcript})
        prompt = model.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        input_ids = model.tokens(prompt)[None, :]
        output = model.decoder.generate(
            input_ids=input_ids, attention_mask=model.torch.ones_like(input_ids),
            max_new_tokens=192, do_sample=False, temperature=None, top_p=None, top_k=None,
            eos_token_id=model.eos, pad_token_id=model.pad,
        )
        return model.tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()

    def run(self, audio, mode, history):
        if mode not in {"transcribe", "conversation"}:
            raise ValueError("Choose Transcribe or Conversation mode.")
        start = perf_counter()
        with TemporaryDirectory() as directory, self.model.torch.inference_mode():
            upload = Path(directory) / "upload"
            upload.write_bytes(audio)
            pcm = self._decode(upload)
            path = Path(directory) / "speech.wav"
            with wave.open(str(path), "wb") as recording:
                recording.setparams((1, SAMPLE_WIDTH, SAMPLE_RATE, 0, "NONE", "not compressed"))
                recording.writeframes(pcm)
            transcript = self.model.transcribe([(path, "")], max_new_tokens=256)[0].strip()
            answer = None
            if mode == "conversation":
                if not transcript:
                    raise ValueError("No words were recognized. Try recording again.")
                answer = self._answer(transcript, history)

        return {"transcript": transcript, "answer": answer, "elapsed_ms": round((perf_counter() - start) * 1000)}
