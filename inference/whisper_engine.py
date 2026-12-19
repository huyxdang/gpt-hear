"""Streaming inference engine for Whisper-large-v3 + 4x MLP projector + Qwen3-4B (LoRA)."""

from math import ceil
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading
from time import perf_counter
from typing import Iterator

import numpy as np


ENCODER = "openai/whisper-large-v3"
DECODER = "Qwen/Qwen3-4B"
DOWNSAMPLE_FACTOR = 4
SAMPLE_RATE = 16_000
SAMPLE_WIDTH = 2
MAX_AUDIO_SECONDS = 30
MAX_HISTORY_TURNS = 6

QA_PROMPT = "Answer the question or follow the instruction in this audio."
ASR_PROMPT = "Transcribe this audio. Output only the transcript."
EMOTION_PROMPT = "What emotion is the speaker expressing? Answer with one word."
AUDIO_SLOT = "{gpt_hear_audio_embeddings}"
EMOTION_LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad")

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise voice assistant. "
    "Answer the spoken request directly in a few natural sentences."
)


def build_projector(encoder_dim: int, decoder_dim: int, downsample_factor: int = DOWNSAMPLE_FACTOR):
    import torch
    import torch.nn as nn

    class AudioProjector(nn.Module):
        """4x temporal downsampling (frame stacking) + LayerNorm + 2-layer GELU MLP."""

        def __init__(self):
            super().__init__()
            self.downsample_factor = downsample_factor
            self.input_dim = encoder_dim * downsample_factor
            self.output_dim = decoder_dim
            self.norm = nn.LayerNorm(self.input_dim)
            self.fc1 = nn.Linear(self.input_dim, decoder_dim)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(decoder_dim, decoder_dim)

        def downsample_and_project(self, sequences: list[torch.Tensor]) -> list[torch.Tensor]:
            stacked_chunks = []
            chunk_lengths = []
            k = self.downsample_factor
            for seq in sequences:
                length, dim = seq.shape
                rem = length % k
                if rem:
                    pad = seq.new_zeros((k - rem, dim))
                    seq = torch.cat((seq, pad), dim=0)
                down_len = seq.size(0) // k
                stacked_chunks.append(seq.reshape(down_len, dim * k))
                chunk_lengths.append(down_len)

            flat = torch.cat(stacked_chunks, dim=0)
            projected = self.fc2(self.act(self.fc1(self.norm(flat))))
            return list(projected.split(chunk_lengths, dim=0))

    return AudioProjector()


class WhisperAgentEngine:
    """Whisper-large-v3 + 4x MLP + Qwen3-4B (merged LoRA) streaming inference engine."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        max_audio_seconds: int = MAX_AUDIO_SECONDS,
        device: str | None = None,
    ):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            WhisperFeatureExtractor,
            WhisperModel,
        )

        self.torch = torch
        self.max_audio_seconds = max_audio_seconds
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._lock = threading.Lock()

        ckpt = Path(checkpoint_path)
        if ckpt.is_dir():
            projector_path = ckpt / "projector.safetensors"
            lora_dir = ckpt / "lora"
        elif ckpt.is_file():
            projector_path = ckpt
            lora_dir = ckpt.parent / "lora"
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

        if not projector_path.is_file():
            raise FileNotFoundError(f"Projector weights not found: {projector_path}")

        downsample_factor = DOWNSAMPLE_FACTOR
        with safe_open(str(projector_path), framework="pt") as handle:
            meta = handle.metadata() or {}
            if "downsample_factor" in meta:
                downsample_factor = int(meta["downsample_factor"])
        self.downsample_factor = downsample_factor

        whisper = WhisperModel.from_pretrained(ENCODER, torch_dtype=torch.bfloat16)
        self.encoder = whisper.encoder.to(self.device).eval().requires_grad_(False)
        self.encoder_dim = whisper.config.d_model
        del whisper

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(ENCODER)
        # Whisper mel hop is 160 samples (100 Hz) and encoder conv2 has stride 2 -> 320 samples/frame (50 Hz).
        self.samples_per_encoder_frame = self.feature_extractor.hop_length * 2

        base_decoder = AutoModelForCausalLM.from_pretrained(
            DECODER,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device)

        has_lora = lora_dir.is_dir() and (lora_dir / "adapter_config.json").is_file()
        if has_lora:
            from peft import PeftModel

            peft_model = PeftModel.from_pretrained(base_decoder, str(lora_dir), is_trainable=False)
            self.decoder = peft_model.merge_and_unload()
            self.has_lora = True
        else:
            self.decoder = base_decoder
            self.has_lora = False

        self.decoder.eval().requires_grad_(False)
        self.decoder.config.use_cache = True
        self.decoder_dim = self.decoder.config.hidden_size

        self.tokenizer = AutoTokenizer.from_pretrained(DECODER)
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad = self.tokenizer.pad_token_id

        self.projector = build_projector(
            encoder_dim=self.encoder_dim,
            decoder_dim=self.decoder_dim,
            downsample_factor=self.downsample_factor,
        ).to(self.device)
        state = load_file(str(projector_path), device=str(self.device))
        self.projector.load_state_dict(state)
        self.projector.eval().requires_grad_(False)

        self.prompt_embeds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.inference_mode():
            for task, prompt in (("asr", ASR_PROMPT), ("emotion", EMOTION_PROMPT), ("qa", QA_PROMPT)):
                before, after = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt + "\n{audio}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ).split("{audio}")
                self.prompt_embeds[task] = (
                    self._embed_text(before).detach(),
                    self._embed_text(after).detach(),
                )

        self.emotion_token_ids: list[int] = []
        for label in EMOTION_LABELS:
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Tokenizer returned empty token IDs for emotion label {label!r}.")
            self.emotion_token_ids.append(ids[0])
        self._emotion_id_tensor = torch.tensor(self.emotion_token_ids, device=self.device, dtype=torch.long)

    def _tokens(self, text: str):
        return self.torch.tensor(
            self.tokenizer.encode(text, add_special_tokens=False),
            device=self.device,
            dtype=self.torch.long,
        )

    def _embed_text(self, text: str):
        return self.decoder.get_input_embeddings()(self._tokens(text))

    def _decode_pcm(self, audio_bytes: bytes) -> np.ndarray:
        with TemporaryDirectory() as directory:
            upload = Path(directory) / "upload"
            upload.write_bytes(audio_bytes)
            try:
                result = subprocess.run(
                    [
                        "ffmpeg", "-nostdin", "-v", "error",
                        "-protocol_whitelist", "file,pipe",
                        "-format_whitelist",
                        "wav,matroska,webm,mp3,mov,mp4,m4a,3gp,3g2,mj2,ogg,flac,aac,aiff",
                        "-i", str(upload),
                        "-map", "0:a:0",
                        "-t", str(self.max_audio_seconds + 0.1),
                        "-ac", "1", "-ar", str(SAMPLE_RATE),
                        "-f", "s16le", "pipe:1",
                    ],
                    capture_output=True,
                    timeout=15,
                    check=True,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                raise ValueError("Could not decode that audio. Try another recording or audio file.") from exc

        if not result.stdout:
            raise ValueError("The recording contains no audio.")
        if len(result.stdout) > self.max_audio_seconds * SAMPLE_RATE * SAMPLE_WIDTH:
            raise ValueError(f"Use a recording of {self.max_audio_seconds} seconds or less.")
        return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768.0

    def encode_audio_bytes(self, clips: list[bytes]):
        torch = self.torch
        waveforms = []
        true_frame_counts = []
        max_samples = self.feature_extractor.n_samples
        max_encoder_frames = self.encoder.config.max_source_positions

        for audio_bytes in clips:
            waveform = self._decode_pcm(audio_bytes)
            effective_samples = min(len(waveform), max_samples)
            enc_frames = max(
                1,
                min(ceil(effective_samples / self.samples_per_encoder_frame), max_encoder_frames),
            )
            waveforms.append(waveform)
            true_frame_counts.append(enc_frames)

        features = self.feature_extractor(
            waveforms,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        ).input_features.to(device=self.device, dtype=self.encoder.dtype)

        with torch.inference_mode():
            encoded = self.encoder(input_features=features).last_hidden_state
            trimmed = [
                encoded[i, :frame_count].float()
                for i, frame_count in enumerate(true_frame_counts)
            ]
            projected = self.projector.downsample_and_project(trimmed)
            target_dtype = self.decoder.dtype
            return [frames.to(target_dtype) for frames in projected]

    def detect_emotion(self, frames) -> dict:
        """Fast single-forward-pass emotion probe over already-projected audio frames."""
        torch = self.torch
        before, after = self.prompt_embeds["emotion"]
        prefix = torch.cat((before, frames, after), dim=0).unsqueeze(0)

        with torch.inference_mode():
            hidden = self.decoder.model(inputs_embeds=prefix, use_cache=False).last_hidden_state
            last_logits = self.decoder.lm_head(hidden[:, -1, :])
            emo_logits = last_logits[0, self._emotion_id_tensor].float()
            probs = torch.softmax(emo_logits, dim=-1).tolist()

        scores = {
            label: round(float(prob), 4)
            for label, prob in zip(EMOTION_LABELS, probs, strict=True)
        }
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        return {"label": EMOTION_LABELS[best_idx], "scores": scores}

    def _build_conversation_prefix(
        self,
        frames_list: list,
        history: list[dict],
        system_prompt: str,
    ):
        torch = self.torch
        sys_text = (system_prompt or "").strip() or DEFAULT_SYSTEM_PROMPT
        messages = [{"role": "system", "content": sys_text}]
        for turn in history:
            messages.append({"role": "user", "content": f"{QA_PROMPT}\n{AUDIO_SLOT}"})
            messages.append({"role": "assistant", "content": turn["answer"]})
        messages.append({"role": "user", "content": f"{QA_PROMPT}\n{AUDIO_SLOT}"})

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        chunks = prompt.split(AUDIO_SLOT)
        if len(chunks) != len(frames_list) + 1:
            raise ValueError("Each spoken chat turn needs exactly one audio input.")

        parts = []
        with torch.inference_mode():
            chunk_embeds = [self._embed_text(text) for text in chunks]
        for text_embed, frames in zip(chunk_embeds[:-1], frames_list, strict=True):
            parts.extend((text_embed, frames))
        parts.append(chunk_embeds[-1])
        return torch.cat(parts, dim=0)

    def stream_run(
        self,
        audio: bytes,
        mode: str = "conversation",
        history: list[dict] | None = None,
        system_prompt: str = "",
        detect_emotion: bool = True,
        max_new_tokens: int = 256,
    ) -> Iterator[dict]:
        """Run audio inference and yield streaming event dicts."""
        from transformers import TextIteratorStreamer

        try:
            if mode not in {"conversation", "transcribe", "emotion"}:
                raise ValueError("Mode must be 'conversation', 'transcribe', or 'emotion'.")

            history = history or []
            t_start = perf_counter()

            with self._lock:
                if mode == "conversation" and history:
                    all_clips = [turn["audio"] for turn in history] + [audio]
                    frames_list = self.encode_audio_bytes(all_clips)
                    current_frames = frames_list[-1]
                else:
                    frames_list = self.encode_audio_bytes([audio])
                    current_frames = frames_list[0]

                if mode == "emotion" or (mode == "conversation" and detect_emotion):
                    t_emo = perf_counter()
                    emo = self.detect_emotion(current_frames)
                    emo_ms = round((perf_counter() - t_emo) * 1000)
                    yield {
                        "type": "emotion",
                        "label": emo["label"],
                        "scores": emo["scores"],
                        "elapsed_ms": emo_ms,
                    }
                    if mode == "emotion":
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

                if mode == "transcribe":
                    before, after = self.prompt_embeds["asr"]
                    prefix = self.torch.cat((before, current_frames, after), dim=0)
                else:
                    prefix = self._build_conversation_prefix(frames_list, history, system_prompt)

                inputs_embeds = prefix.unsqueeze(0)
                attention_mask = self.torch.ones(
                    (1, prefix.size(0)),
                    device=self.device,
                    dtype=self.torch.long,
                )

                streamer = TextIteratorStreamer(
                    self.tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                )
                gen_error: list[BaseException] = []

                def _generate():
                    try:
                        with self.torch.inference_mode():
                            self.decoder.generate(
                                inputs_embeds=inputs_embeds,
                                attention_mask=attention_mask,
                                do_sample=False,
                                temperature=None,
                                top_p=None,
                                top_k=None,
                                max_new_tokens=max_new_tokens,
                                eos_token_id=self.eos,
                                pad_token_id=self.pad,
                                use_cache=True,
                                streamer=streamer,
                            )
                    except BaseException as exc:  # pragma: no cover - surfaced to caller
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
                num_tokens = len(self.tokenizer.encode(full_text, add_special_tokens=False)) if full_text else 0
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
            yield {"type": "error", "message": str(exc)}
