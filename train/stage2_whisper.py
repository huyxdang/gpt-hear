"""Train the gpt-hear Phase 1 Stage 2a Whisper-large-v3 + Qwen3-4B (LoRA) model on Modal.

Initializes the 4x temporal downsampling 2-layer MLP projector from a Stage 1
Whisper checkpoint, attaches PEFT LoRA adapters to Qwen3-4B (attention + MLP),
and trains jointly on VoiceAssistant-400K spoken Q&A with LibriSpeech ASR and
CREMA-D emotion replay to prevent catastrophic forgetting.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from math import ceil, cos, isfinite, pi
import os
from pathlib import Path
import random
import re
import shutil
from time import perf_counter
import uuid

import modal


VOICEASSISTANT_DIR = Path("/voiceassistant")
LIBRISPEECH_DIR = Path("/librispeech")
EMOTION_DIR = Path("/emotion")
STAGE1_DIR = Path("/stage1")
RUNS_DIR = Path("/runs")

ENCODER = "openai/whisper-large-v3"
DECODER = "Qwen/Qwen3-4B"
DOWNSAMPLE_FACTOR = 4
SAMPLE_RATE = 16_000
MAX_TARGET_TOKENS = 192

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

QA_PROMPT = "Answer the question or follow the instruction in this audio."
ASR_PROMPT = "Transcribe this audio. Output only the transcript."
EMOTION_PROMPT = "What emotion is the speaker expressing? Answer with one word."
TASK_PROMPTS = {
    "qa": QA_PROMPT,
    "asr": ASR_PROMPT,
    "emotion": EMOTION_PROMPT,
}
AUDIO_SLOT = "{gpt_hear_audio_embeddings}"

CREMA_EMOTION_MAP = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}
EMOTION_LABELS = tuple(sorted(CREMA_EMOTION_MAP.values()))

DEFAULT_STAGE1_CHECKPOINT = "4929f70165eb/best.safetensors"
DEFAULT_QA_DATASET = "voiceassistant-v1-train30000-dev500-seed42"
BEST_MAX_WER = 0.08
BEST_MIN_EMOTION_ACC = 0.65

GPU = os.environ.get("GPT_HEAR_GPU", "A100-80GB")
DEFAULT_BATCH_SIZE = 8 if GPU in ("H100", "H100!", "A100-80GB") else 2
DEFAULT_GRAD_ACCUM = 2 if DEFAULT_BATCH_SIZE == 8 else 8

VOICEASSISTANT_VOLUME_NAME = os.environ.get("GPT_HEAR_STAGE2_DATA_VOLUME", "gpt-hear-stage2-data")
LIBRISPEECH_VOLUME_NAME = os.environ.get("GPT_HEAR_DATA_VOLUME", "gpt-hear-librispeech")
EMOTION_VOLUME_NAME = os.environ.get("GPT_HEAR_EMOTION_VOLUME", "gpt-hear-emotion-data")
STAGE1_VOLUME_NAME = os.environ.get("GPT_HEAR_STAGE1_WHISPER_VOLUME", "gpt-hear-stage1-whisper-runs")
RUNS_VOLUME_NAME = os.environ.get("GPT_HEAR_STAGE2_WHISPER_VOLUME", "gpt-hear-stage2-whisper-runs")

app = modal.App("gpt-hear-stage2-whisper")
voiceassistant_volume = modal.Volume.from_name(VOICEASSISTANT_VOLUME_NAME, create_if_missing=False)
librispeech_volume = modal.Volume.from_name(LIBRISPEECH_VOLUME_NAME, create_if_missing=False)
emotion_volume = modal.Volume.from_name(EMOTION_VOLUME_NAME, create_if_missing=False)
stage1_volume = modal.Volume.from_name(STAGE1_VOLUME_NAME, create_if_missing=False)
model_volume = modal.Volume.from_name("gpt-hear-model-cache", create_if_missing=True)
run_volume = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)

training_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.7.1",
        "torchaudio==2.7.1",
        "transformers==4.51.3",
        "peft==0.15.2",
        "safetensors",
        "soundfile",
        "jiwer",
        "numpy",
    )
    .env({"HF_HOME": "/models/huggingface"})
)


@dataclass(frozen=True)
class Example:
    path: Path
    target: str
    task: str
    speaker: str = ""
    example_id: str = ""
    question: str = ""


def read_voiceassistant_split(dataset_dir: Path, split: str) -> list[Example]:
    manifest = dataset_dir / f"{split}.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing VoiceAssistant manifest {manifest}. Ensure gpt-hear-stage2-data is populated."
        )
    examples = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append(
            Example(
                path=dataset_dir / row["audio_path"],
                target=row["answer"],
                task="qa",
                example_id=str(row.get("id", "")),
                question=str(row.get("question", "")),
            )
        )
    if not examples:
        raise ValueError(f"No VoiceAssistant examples in {manifest}.")
    return examples


def read_librispeech_split(path: Path) -> list[Example]:
    examples = []
    for chapter in sorted(path.glob("*/*/*.trans.txt")):
        speaker_id = chapter.parents[1].name
        for line in chapter.read_text(encoding="utf-8").splitlines():
            clip_id, transcript = line.split(maxsplit=1)
            examples.append(
                Example(
                    path=chapter.with_name(f"{clip_id}.flac"),
                    target=transcript,
                    task="asr",
                    speaker=speaker_id,
                    example_id=clip_id,
                )
            )
    if not examples:
        raise ValueError(f"No LibriSpeech transcripts under {path}. Run train/stage1.py::prepare first.")
    return examples


def read_emotion_split(root: Path, split: str) -> list[Example]:
    manifest = root / f"{split}.jsonl"
    if not manifest.is_file():
        raise ValueError(f"Missing emotion manifest {manifest}. Run train/stage1_whisper.py::prepare_emotion first.")
    examples = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        examples.append(
            Example(
                path=root / item["path"],
                target=item["label"],
                task="emotion",
                speaker=str(item.get("actor_id", "")),
                example_id=Path(item["path"]).stem,
            )
        )
    if not examples:
        raise ValueError(f"No emotion examples in {manifest}.")
    return examples


def sample_replay(examples: list[Example], count: int, rng: random.Random) -> list[Example]:
    if count <= 0:
        return []
    if count <= len(examples):
        return rng.sample(examples, count)
    full_copies, remainder = divmod(count, len(examples))
    sampled = list(examples) * full_copies
    if remainder:
        sampled.extend(rng.sample(examples, remainder))
    return sampled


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

            nn.init.normal_(self.fc1.weight, std=0.02)
            nn.init.zeros_(self.fc1.bias)
            nn.init.normal_(self.fc2.weight, std=0.02)
            nn.init.zeros_(self.fc2.bias)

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


class WhisperStage2Model:
    """Frozen Whisper-large-v3 encoder + trainable 4x MLP projector + Qwen3-4B with PEFT LoRA."""

    def __init__(
        self,
        downsample_factor: int = DOWNSAMPLE_FACTOR,
        cache_dir: Path | None = Path("/tmp/whisper_feature_cache"),
        lora_adapter_dir: Path | None = None,
        is_trainable: bool = True,
    ):
        import torch
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperFeatureExtractor, WhisperModel

        self.torch = torch
        self.downsample_factor = downsample_factor
        self.cache_dir = cache_dir
        self.cache_hits = 0
        self.cache_misses = 0
        self._cache_writes = 0
        self._cache_disk_full = False
        self._grad_ckpt_enabled = False
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        whisper = WhisperModel.from_pretrained(ENCODER, torch_dtype=torch.bfloat16)
        self.encoder = whisper.encoder.cuda().eval().requires_grad_(False)
        self.encoder_dim = whisper.config.d_model
        del whisper

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(ENCODER)
        # Whisper mel hop is 160 samples (100 Hz) and encoder conv2 has stride 2 -> 320 samples/frame (50 Hz).
        self.samples_per_encoder_frame = self.feature_extractor.hop_length * 2

        base_decoder = AutoModelForCausalLM.from_pretrained(
            DECODER,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).cuda()
        base_decoder.requires_grad_(False)

        if lora_adapter_dir is not None:
            self.decoder = PeftModel.from_pretrained(
                base_decoder,
                str(lora_adapter_dir),
                is_trainable=is_trainable,
            ).cuda()
        else:
            lora_config = LoraConfig(
                r=LORA_R,
                lora_alpha=LORA_ALPHA,
                lora_dropout=LORA_DROPOUT,
                target_modules=list(LORA_TARGET_MODULES),
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )
            self.decoder = get_peft_model(base_decoder, lora_config).cuda()

        self.decoder_dim = self.decoder.config.hidden_size
        self.tokenizer = AutoTokenizer.from_pretrained(DECODER)
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad = self.tokenizer.pad_token_id

        self.prompt_embeds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for task, prompt in TASK_PROMPTS.items():
                before, after = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt + "\n{audio}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ).split("{audio}")
                self.prompt_embeds[task] = (
                    self.embed(self.tokens(before)).detach(),
                    self.embed(self.tokens(after)).detach(),
                )

        self.projector = build_projector(
            encoder_dim=self.encoder_dim,
            decoder_dim=self.decoder_dim,
            downsample_factor=downsample_factor,
        ).cuda()

        if is_trainable:
            self.decoder.enable_input_require_grads()
            self.set_training_mode(True)
        else:
            self.set_training_mode(False)

    def set_training_mode(self, training: bool):
        base_lm = self.decoder.get_base_model()
        if training:
            self.projector.train()
            self.decoder.train()
            base_lm.config.use_cache = False
            if not self._grad_ckpt_enabled:
                self.decoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                self._grad_ckpt_enabled = True
        else:
            self.projector.eval()
            self.decoder.eval()
            if self._grad_ckpt_enabled:
                self.decoder.gradient_checkpointing_disable()
                self._grad_ckpt_enabled = False
            base_lm.config.use_cache = True

    def tokens(self, text: str):
        return self.torch.tensor(
            self.tokenizer.encode(text, add_special_tokens=False),
            device=self.decoder.device,
            dtype=self.torch.long,
        )

    def embed(self, ids):
        return self.decoder.get_input_embeddings()(ids)

    def _cache_path(self, audio_path: Path) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha1(str(audio_path).encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / f"{key}.pt"

    def audio_frames(self, examples: list[Example]):
        import soundfile

        torch = self.torch
        device = self.decoder.device
        paths = [ex.path if isinstance(ex, Example) else Path(ex[0]) for ex in examples]
        trimmed: list[torch.Tensor | None] = [None] * len(paths)
        misses: list[tuple[int, Path, Path | None]] = []

        for idx, audio_path in enumerate(paths):
            cpath = self._cache_path(audio_path)
            if cpath is not None and cpath.is_file():
                try:
                    cached = torch.load(cpath, map_location=device, weights_only=True)
                    trimmed[idx] = cached.float()
                    self.cache_hits += 1
                    continue
                except Exception:
                    pass
            misses.append((idx, audio_path, cpath))

        if misses:
            waveforms = []
            true_frame_counts = []
            max_samples = self.feature_extractor.n_samples
            max_encoder_frames = self.encoder.config.max_source_positions

            for _, audio_path, _ in misses:
                waveform, rate = soundfile.read(audio_path, dtype="float32")
                if rate != SAMPLE_RATE or waveform.ndim != 1:
                    raise ValueError(
                        f"Expected mono {SAMPLE_RATE} Hz audio: {audio_path} (got rate={rate}, ndim={waveform.ndim})"
                    )
                effective_samples = min(len(waveform), max_samples)
                enc_frames = max(1, min(ceil(effective_samples / self.samples_per_encoder_frame), max_encoder_frames))
                waveforms.append(waveform)
                true_frame_counts.append(enc_frames)

            features = self.feature_extractor(
                waveforms,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
            ).input_features.to(device=device, dtype=self.encoder.dtype)

            with torch.no_grad():
                encoded = self.encoder(input_features=features).last_hidden_state

            # Slice each example to its true 50 Hz frame count so Qwen never receives 30s silence padding.
            for miss_i, ((orig_idx, _, cpath), frame_count) in enumerate(zip(misses, true_frame_counts, strict=True)):
                frames_bf16 = encoded[miss_i, :frame_count]
                trimmed[orig_idx] = frames_bf16.float()
                self.cache_misses += 1
                if cpath is not None and not self._cache_disk_full and not cpath.is_file():
                    if self._cache_writes % 64 == 0:
                        free_gib = shutil.disk_usage(self.cache_dir).free / (1024**3)
                        if free_gib < 8.0:
                            self._cache_disk_full = True
                            print(f"[cache] pausing /tmp feature cache writes (free_gib={free_gib:.1f})", flush=True)
                    if not self._cache_disk_full:
                        tmp_path = cpath.with_suffix(".pt.tmp")
                        try:
                            torch.save(frames_bf16.detach().cpu(), tmp_path)
                            tmp_path.replace(cpath)
                            self._cache_writes += 1
                        except OSError:
                            self._cache_disk_full = True
                            tmp_path.unlink(missing_ok=True)

        projected = self.projector.downsample_and_project(trimmed)
        target_dtype = self.decoder.dtype
        return [frames.to(target_dtype) for frames in projected]

    def audio_prefixes(self, examples: list[Example]):
        frames_list = self.audio_frames(examples)
        prefixes = []
        for example, frames in zip(examples, frames_list, strict=True):
            before, after = self.prompt_embeds[example.task]
            prefixes.append(self.torch.cat((before, frames, after), dim=0))
        return prefixes

    def audio_chat_prefix(self, messages, audio_frames):
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        chunks = prompt.split(AUDIO_SLOT)
        if len(chunks) != len(audio_frames) + 1:
            raise ValueError("Each spoken chat turn needs exactly one audio input.")
        prefix = []
        with self.torch.no_grad():
            chunk_embeds = [self.embed(self.tokens(text)) for text in chunks]
        for text_embed, frames in zip(chunk_embeds[:-1], audio_frames, strict=True):
            prefix.extend((text_embed, frames))
        prefix.append(chunk_embeds[-1])
        return self.torch.cat(prefix, dim=0)

    def loss(self, examples: list[Example], per_example: bool = False):
        torch = self.torch
        sequences, labels = [], []
        for prefix, example in zip(self.audio_prefixes(examples), examples, strict=True):
            target = self.tokens(example.target + "<|im_end|>")
            with torch.no_grad():
                target_embeds = self.embed(target)
            sequences.append(torch.cat((prefix, target_embeds), dim=0))
            labels.append(torch.cat((target.new_full((len(prefix),), -100), target)))
        padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        targets = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)[:, 1:]
        lengths = torch.tensor([len(sequence) for sequence in sequences], device=padded.device)
        attention = torch.arange(padded.size(1), device=padded.device)[None, :] < lengths[:, None]

        # Call Qwen3Model via get_base_model().model so LoRA adapters run in-place and
        # lm_head is computed only on supervised target positions (saving VRAM).
        base_lm = self.decoder.get_base_model()
        hidden = base_lm.model(inputs_embeds=padded, attention_mask=attention, use_cache=False).last_hidden_state
        supervised = targets != -100
        logits = base_lm.lm_head(hidden[:, :-1][supervised]).float()
        target_tokens = targets[supervised]
        if per_example:
            token_losses = torch.nn.functional.cross_entropy(logits, target_tokens, reduction="none")
            per_ex_counts = supervised.sum(dim=1).tolist()
            example_losses = torch.stack([
                chunk.mean() for chunk in token_losses.split(per_ex_counts) if chunk.numel() > 0
            ])
            return example_losses.mean(), target_tokens.numel()
        return torch.nn.functional.cross_entropy(logits, target_tokens), target_tokens.numel()

    def generate(self, examples: list[Example], max_new_tokens: int) -> list[str]:
        return self.generate_from_prefixes(self.audio_prefixes(examples), max_new_tokens)

    def generate_from_prefixes(self, prefixes, max_new_tokens: int) -> list[str]:
        torch = self.torch
        max_length = max(map(len, prefixes))
        padded = torch.stack([
            torch.nn.functional.pad(prefix, (0, 0, max_length - len(prefix), 0))
            for prefix in prefixes
        ])
        lengths = torch.tensor([len(prefix) for prefix in prefixes], device=padded.device)
        attention = torch.arange(max_length, device=padded.device)[None, :] >= (max_length - lengths[:, None])
        generated = self.decoder.generate(
            inputs_embeds=padded,
            attention_mask=attention,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.eos,
            pad_token_id=self.pad,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)


def normalize_asr(text: str) -> str:
    return " ".join(re.findall(r"[A-Z0-9']+", text.upper().replace("’", "'")))


def normalize_emotion(text: str) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    return words[0] if words else ""


def token_f1(prediction: str, reference: str) -> float:
    words = Counter(re.findall(r"\w+", prediction.casefold()))
    expected = Counter(re.findall(r"\w+", reference.casefold()))
    total = sum(words.values()) + sum(expected.values())
    return 2 * sum((words & expected).values()) / total if total else 0.0


def batches(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def score_qa(
    model: WhisperStage2Model,
    examples: list[Example],
    batch_size: int,
    preview_examples: int,
    preview_path: Path | None,
    label: str,
) -> dict:
    total_loss = 0.0
    tokens = clips = 0
    start = perf_counter()
    print(f"{label} status=running clips_total={len(examples)}", flush=True)
    model.set_training_mode(False)
    with model.torch.no_grad():
        for batch_number, batch in enumerate(batches(examples, batch_size), start=1):
            loss, count = model.loss(batch)
            total_loss += loss.item() * count
            tokens += count
            clips += len(batch)
            if batch_number % 10 == 0 and clips < len(examples):
                print(f"{label} clips={clips}/{len(examples)} elapsed_s={perf_counter() - start:.1f}", flush=True)

        preview_subset = examples[:preview_examples] if preview_examples > 0 else examples
        predictions: list[str] = []
        for batch in batches(preview_subset, batch_size):
            predictions.extend(pred.strip() for pred in model.generate(batch, max_new_tokens=MAX_TARGET_TOKENS))

    f1_scores = []
    preview_rows = []
    for ex, pred in zip(preview_subset, predictions, strict=True):
        f1 = token_f1(pred, ex.target)
        f1_scores.append(f1)
        preview_rows.append({
            "id": ex.example_id,
            "question": ex.question,
            "reference": ex.target,
            "prediction": pred,
            "token_f1": round(f1, 4),
        })

    if preview_path is not None:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        with preview_path.open("w", encoding="utf-8") as handle:
            for row in preview_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    loss_avg = total_loss / max(tokens, 1)
    mean_f1 = sum(f1_scores) / max(len(f1_scores), 1)
    elapsed = perf_counter() - start
    print(
        f"{label} status=done loss={loss_avg:.4f} token_f1={mean_f1:.4f} "
        f"clips={clips} preview_clips={len(preview_rows)} elapsed_s={elapsed:.1f}",
        flush=True,
    )
    return {
        "loss": loss_avg,
        "token_f1": mean_f1,
        "clips": clips,
        "preview_clips": len(preview_rows),
        "target_tokens": tokens,
    }


def score_asr(model: WhisperStage2Model, examples: list[Example], batch_size: int, label: str) -> dict:
    from jiwer import process_words

    substitutions = deletions = insertions = words = tokens = clips = 0
    total_loss = 0.0
    start = perf_counter()
    print(f"{label} status=running clips_total={len(examples)}", flush=True)
    model.set_training_mode(False)
    with model.torch.no_grad():
        for batch_number, batch in enumerate(batches(examples, batch_size), start=1):
            loss, count = model.loss(batch)
            total_loss += loss.item() * count
            tokens += count
            preds = model.generate(batch, max_new_tokens=192)
            result = process_words(
                [normalize_asr(ex.target) for ex in batch],
                [normalize_asr(pred) for pred in preds],
            )
            substitutions += result.substitutions
            deletions += result.deletions
            insertions += result.insertions
            words += result.hits + result.substitutions + result.deletions
            clips += len(batch)
            if batch_number % 10 == 0 and clips < len(examples):
                print(f"{label} clips={clips}/{len(examples)} elapsed_s={perf_counter() - start:.1f}", flush=True)

    loss = total_loss / max(tokens, 1)
    wer = (substitutions + deletions + insertions) / max(words, 1)
    print(
        f"{label} status=done loss={loss:.4f} wer={wer:.2%} clips={clips} target_tokens={tokens} "
        f"reference_words={words} substitutions={substitutions} deletions={deletions} "
        f"insertions={insertions} elapsed_s={perf_counter() - start:.1f}",
        flush=True,
    )
    return {
        "loss": loss,
        "wer": wer,
        "clips": clips,
        "reference_words": words,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


def score_emotion(model: WhisperStage2Model, examples: list[Example], batch_size: int, label: str) -> dict:
    tokens = clips = correct = unknown = 0
    total_loss = 0.0
    class_correct: Counter[str] = Counter()
    class_total: Counter[str] = Counter()
    start = perf_counter()
    print(f"{label} status=running clips_total={len(examples)}", flush=True)
    model.set_training_mode(False)
    with model.torch.no_grad():
        for batch_number, batch in enumerate(batches(examples, batch_size), start=1):
            loss, count = model.loss(batch)
            total_loss += loss.item() * count
            tokens += count
            preds = model.generate(batch, max_new_tokens=8)
            for ex, raw_pred in zip(batch, preds, strict=True):
                gold = normalize_emotion(ex.target)
                pred = normalize_emotion(raw_pred)
                class_total[gold] += 1
                if pred == gold:
                    correct += 1
                    class_correct[gold] += 1
                elif pred not in EMOTION_LABELS:
                    unknown += 1
            clips += len(batch)
            if batch_number % 10 == 0 and clips < len(examples):
                print(f"{label} clips={clips}/{len(examples)} elapsed_s={perf_counter() - start:.1f}", flush=True)

    loss = total_loss / max(tokens, 1)
    accuracy = correct / max(clips, 1)
    per_class = {
        cls: round(class_correct[cls] / class_total[cls], 4)
        for cls in EMOTION_LABELS
        if class_total[cls] > 0
    }
    macro_accuracy = sum(per_class.values()) / max(len(per_class), 1)
    per_class_str = " ".join(f"{cls}={acc:.1%}" for cls, acc in per_class.items())
    print(
        f"{label} status=done loss={loss:.4f} acc={accuracy:.2%} macro_acc={macro_accuracy:.2%} "
        f"correct={correct}/{clips} unknown={unknown} {per_class_str} elapsed_s={perf_counter() - start:.1f}",
        flush=True,
    )
    return {
        "loss": loss,
        "accuracy": accuracy,
        "macro_accuracy": macro_accuracy,
        "correct": correct,
        "clips": clips,
        "unknown": unknown,
        "per_class": per_class,
        "class_total": {cls: class_total[cls] for cls in EMOTION_LABELS if class_total[cls] > 0},
    }


def lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + cos(pi * progress))


def is_better_checkpoint(
    candidate: tuple[bool, float],
    current_best: tuple[bool, float] | None,
) -> bool:
    if current_best is None:
        return True
    cand_ok, cand_loss = candidate
    best_ok, best_loss = current_best
    if cand_ok != best_ok:
        return cand_ok
    return cand_loss < best_loss


def save_stage2_checkpoint(
    model: WhisperStage2Model,
    target_dir: Path,
    meta: dict,
):
    from safetensors.torch import save_file

    staging_dir = target_dir.with_name(f".{target_dir.name}.tmp-{uuid.uuid4().hex[:8]}")
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        projector_state = {key: value.detach().cpu() for key, value in model.projector.state_dict().items()}
        projector_meta = {
            "encoder": ENCODER,
            "decoder": DECODER,
            "downsample_factor": str(model.downsample_factor),
            "encoder_dim": str(model.encoder_dim),
            "decoder_dim": str(model.decoder_dim),
            "qa_prompt": QA_PROMPT,
            "asr_prompt": ASR_PROMPT,
            "emotion_prompt": EMOTION_PROMPT,
            "emotion_labels": ",".join(EMOTION_LABELS),
            "stage1_checkpoint": str(meta.get("stage1_checkpoint", "")),
            "epoch": str(meta.get("epoch", "")),
            "step": str(meta.get("step", "")),
        }
        save_file(projector_state, staging_dir / "projector.safetensors", metadata=projector_meta)
        model.decoder.save_pretrained(str(staging_dir / "lora"))
        (staging_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        if target_dir.exists():
            shutil.rmtree(target_dir)
        staging_dir.rename(target_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


@app.function(
    image=training_image,
    gpu=GPU,
    timeout=24 * 3600,
    cpu=4,
    memory=32768,
    volumes={
        str(VOICEASSISTANT_DIR): voiceassistant_volume,
        str(LIBRISPEECH_DIR): librispeech_volume,
        str(EMOTION_DIR): emotion_volume,
        str(STAGE1_DIR): stage1_volume,
        "/models": model_volume,
        str(RUNS_DIR): run_volume,
    },
)
def run(
    stage1_checkpoint: str,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lora_lr: float,
    projector_lr: float,
    warmup_ratio: float,
    max_steps: int,
    eval_every: int,
    asr_replay: int,
    emotion_replay: int,
    qa_dataset: str,
    qa_dev_examples: int,
    asr_dev_examples: int,
    emotion_dev_examples: int,
    preview_examples: int,
    seed: int,
    test_checkpoint: str,
    test_examples: int,
    resume_checkpoint: str = "",
):
    import torch
    from safetensors.torch import load_file

    voiceassistant_volume.reload()
    librispeech_volume.reload()
    emotion_volume.reload()
    stage1_volume.reload()
    run_volume.reload()

    qa_root = VOICEASSISTANT_DIR / qa_dataset
    librispeech_root = LIBRISPEECH_DIR / "LibriSpeech"
    emotion_root = EMOTION_DIR / "crema_d"

    torch.manual_seed(seed)
    rng = random.Random(seed)

    if test_checkpoint:
        ckpt_dir = RUNS_DIR / test_checkpoint
        proj_path = ckpt_dir / "projector.safetensors"
        lora_dir = ckpt_dir / "lora"
        if not proj_path.is_file() or not lora_dir.is_dir():
            raise ValueError(
                f"Stage 2 checkpoint directory is missing projector.safetensors or lora/: {test_checkpoint}"
            )
        asr_test = read_librispeech_split(librispeech_root / "test-clean")
        emo_test = read_emotion_split(emotion_root, "test")
        qa_test = read_voiceassistant_split(qa_root, "dev")
        if test_examples > 0:
            asr_test = rng.sample(asr_test, min(test_examples, len(asr_test)))
            emo_test = rng.sample(emo_test, min(test_examples, len(emo_test)))
            qa_test = rng.sample(qa_test, min(test_examples, len(qa_test)))

        model = WhisperStage2Model(lora_adapter_dir=lora_dir, is_trainable=False)
        model_volume.commit()
        model.projector.load_state_dict(load_file(proj_path))

        asr_metrics = score_asr(
            model,
            asr_test,
            batch_size,
            f"[test-asr] split=test-clean checkpoint={test_checkpoint}",
        )
        emo_metrics = score_emotion(
            model,
            emo_test,
            batch_size,
            f"[test-emotion] split=crema_d/test checkpoint={test_checkpoint}",
        )
        qa_preview_path = ckpt_dir.parent / "test_qa_predictions.jsonl"
        qa_metrics = score_qa(
            model,
            qa_test,
            batch_size,
            preview_examples=preview_examples,
            preview_path=qa_preview_path,
            label=f"[test-qa] split=voiceassistant/dev checkpoint={test_checkpoint}",
        )
        run_volume.commit()
        return {
            "checkpoint": test_checkpoint,
            "asr_test": asr_metrics,
            "emotion_test": emo_metrics,
            "qa_dev": qa_metrics,
        }

    qa_train = read_voiceassistant_split(qa_root, "train")
    qa_dev_full = read_voiceassistant_split(qa_root, "dev")
    asr_train_full = read_librispeech_split(librispeech_root / "train-clean-100")
    asr_dev_full = read_librispeech_split(librispeech_root / "dev-clean")
    emo_train_full = read_emotion_split(emotion_root, "train")
    emo_dev_full = read_emotion_split(emotion_root, "dev")

    qa_dev = qa_dev_full[: min(qa_dev_examples, len(qa_dev_full))] if qa_dev_examples > 0 else list(qa_dev_full)
    asr_dev = rng.sample(asr_dev_full, min(asr_dev_examples, len(asr_dev_full))) if asr_dev_examples > 0 else list(asr_dev_full)
    emo_dev = rng.sample(emo_dev_full, min(emotion_dev_examples, len(emo_dev_full))) if emotion_dev_examples > 0 else list(emo_dev_full)

    if resume_checkpoint:
        resume_dir = RUNS_DIR / resume_checkpoint
        resume_proj = resume_dir / "projector.safetensors"
        resume_lora = resume_dir / "lora"
        if not resume_proj.is_file() or not resume_lora.is_dir():
            raise ValueError(f"Resume checkpoint is missing projector.safetensors or lora/: {resume_checkpoint}")
        model = WhisperStage2Model(lora_adapter_dir=resume_lora, is_trainable=True)
        model.projector.load_state_dict(load_file(resume_proj))
        print(f"[resume] loaded projector + LoRA weights from {resume_checkpoint}", flush=True)
    else:
        stage1_path = STAGE1_DIR / stage1_checkpoint
        if not stage1_path.is_file():
            raise FileNotFoundError(f"Stage 1 checkpoint does not exist: {stage1_checkpoint}")
        model = WhisperStage2Model(is_trainable=True)
        model.projector.load_state_dict(load_file(stage1_path))
        print(f"[init] loaded Stage 1 projector weights from {stage1_checkpoint}", flush=True)
    model_volume.commit()

    lora_trainable = [p for p in model.decoder.parameters() if p.requires_grad]
    projector_trainable = [p for p in model.projector.parameters() if p.requires_grad]
    all_trainable = lora_trainable + projector_trainable
    lora_params = sum(p.numel() for p in lora_trainable)
    projector_params = sum(p.numel() for p in projector_trainable)
    trainable_params = lora_params + projector_params

    effective_batch_size = batch_size * grad_accum
    clips_per_epoch = len(qa_train) + asr_replay + emotion_replay
    steps_per_epoch = ceil(clips_per_epoch / effective_batch_size)
    total_steps = min(steps_per_epoch * epochs, max_steps) if max_steps else steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio) if total_steps > 1 else 0

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_trainable, "lr": lora_lr, "weight_decay": 0.01},
            {"params": projector_trainable, "lr": projector_lr, "weight_decay": 0.01},
        ]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_multiplier(s, total_steps, warmup_steps),
    )

    run_id = uuid.uuid4().hex[:12]
    output = RUNS_DIR / run_id
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"

    run_config = {
        "run_id": run_id,
        "gpu": torch.cuda.get_device_name(),
        "encoder": ENCODER,
        "decoder": DECODER,
        "stage1_checkpoint": stage1_checkpoint,
        "resume_checkpoint": resume_checkpoint,
        "qa_dataset": qa_dataset,
        "downsample_factor": model.downsample_factor,
        "encoder_dim": model.encoder_dim,
        "decoder_dim": model.decoder_dim,
        "lora": {
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "target_modules": list(LORA_TARGET_MODULES),
        },
        "trainable_params": {
            "total": trainable_params,
            "lora": lora_params,
            "projector": projector_params,
        },
        "prompts": dict(TASK_PROMPTS),
        "emotion_labels": list(EMOTION_LABELS),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": effective_batch_size,
            "lora_lr": lora_lr,
            "projector_lr": projector_lr,
            "warmup_ratio": warmup_ratio,
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "max_steps": max_steps,
            "eval_every": eval_every,
            "seed": seed,
            "best_max_wer": BEST_MAX_WER,
            "best_min_emotion_acc": BEST_MIN_EMOTION_ACC,
        },
        "data": {
            "qa_train": len(qa_train),
            "asr_replay_per_epoch": asr_replay,
            "emotion_replay_per_epoch": emotion_replay,
            "clips_per_epoch": clips_per_epoch,
            "qa_dev": len(qa_dev),
            "asr_dev": len(asr_dev),
            "emotion_dev": len(emo_dev),
            "preview_examples": preview_examples,
        },
        "history": [],
    }
    config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    run_volume.commit()

    print(
        f"Run {run_id} | GPU={torch.cuda.get_device_name()} | batch_size={batch_size} "
        f"| grad_accum={grad_accum} | trainable_params={trainable_params:,} "
        f"(lora={lora_params:,}, projector={projector_params:,}) "
        f"| train={clips_per_epoch} (qa={len(qa_train)}, asr={asr_replay}, emotion={emotion_replay}) "
        f"| dev=(qa={len(qa_dev)}, asr={len(asr_dev)}, emotion={len(emo_dev)}) "
        f"| {ENCODER} (4x MLP) -> {DECODER} (LoRA r={LORA_R}, alpha={LORA_ALPHA}) | stage1={stage1_checkpoint}",
        flush=True,
    )

    step = 0
    best_key: tuple[bool, float] | None = None
    best_checkpoint = ""
    best_summary: dict = {}

    def run_validation_and_checkpoint(epoch: int, cur_step: int, train_loss_avg: float, ckpt_name: str) -> dict:
        nonlocal best_key, best_checkpoint, best_summary

        preview_path = output / "dev_previews" / f"step-{cur_step}.jsonl"
        qa_metrics = score_qa(
            model,
            qa_dev,
            batch_size,
            preview_examples=preview_examples,
            preview_path=preview_path,
            label=f"[dev-qa] split=voiceassistant/dev epoch={epoch} step={cur_step}",
        )
        asr_metrics = score_asr(
            model,
            asr_dev,
            batch_size,
            label=f"[dev-asr] split=dev-clean epoch={epoch} step={cur_step}",
        )
        emo_metrics = score_emotion(
            model,
            emo_dev,
            batch_size,
            label=f"[dev-emotion] split=crema_d/dev epoch={epoch} step={cur_step}",
        )

        constraints_met = (
            asr_metrics["wer"] <= BEST_MAX_WER and emo_metrics["accuracy"] >= BEST_MIN_EMOTION_ACC
        )
        candidate_key = (constraints_met, qa_metrics["loss"])

        ckpt_dir = output / ckpt_name
        rel_ckpt = ckpt_dir.relative_to(RUNS_DIR).as_posix()
        record = {
            "epoch": epoch,
            "step": cur_step,
            "checkpoint": rel_ckpt,
            "stage1_checkpoint": stage1_checkpoint,
            "train_loss_avg": round(train_loss_avg, 4),
            "qa_dev": qa_metrics,
            "asr_dev": asr_metrics,
            "emotion_dev": emo_metrics,
            "constraints_met": constraints_met,
        }
        save_stage2_checkpoint(model, ckpt_dir, record)
        print(f"[checkpoint] epoch={epoch} step={cur_step} path={rel_ckpt}", flush=True)

        if ckpt_name != "latest":
            save_stage2_checkpoint(model, output / "latest", {**record, "source_checkpoint": rel_ckpt})

        if is_better_checkpoint(candidate_key, best_key):
            best_key = candidate_key
            best_checkpoint = rel_ckpt
            best_summary = record
            best_dir = output / "best"
            save_stage2_checkpoint(model, best_dir, {**record, "source_checkpoint": rel_ckpt})
            run_config["best"] = {
                "checkpoint": rel_ckpt,
                "best_alias": best_dir.relative_to(RUNS_DIR).as_posix(),
                "epoch": epoch,
                "step": cur_step,
                "constraints_met": constraints_met,
                "qa_loss": qa_metrics["loss"],
                "qa_f1": qa_metrics["token_f1"],
                "dev_wer": asr_metrics["wer"],
                "dev_emotion_acc": emo_metrics["accuracy"],
                "dev_emotion_macro_acc": emo_metrics["macro_accuracy"],
            }
            print(
                f"[best] epoch={epoch} step={cur_step} checkpoint={rel_ckpt} "
                f"qa_loss={qa_metrics['loss']:.4f} qa_f1={qa_metrics['token_f1']:.4f} "
                f"dev_wer={asr_metrics['wer']:.2%} dev_emotion_acc={emo_metrics['accuracy']:.2%}",
                flush=True,
            )

        run_config["history"].append(record)
        config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
        run_volume.commit()
        return record

    for epoch in range(1, epochs + 1):
        asr_epoch = sample_replay(asr_train_full, asr_replay, rng)
        emo_epoch = sample_replay(emo_train_full, emotion_replay, rng)
        train_pool = list(qa_train) + asr_epoch + emo_epoch
        rng.shuffle(train_pool)

        epoch_steps = ceil(len(train_pool) / effective_batch_size)
        if max_steps:
            epoch_steps = min(epoch_steps, max_steps - step)
        if epoch_steps <= 0:
            break

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        validation_seconds = 0.0
        clips_seen = tokens_seen = 0
        loss_sum = 0.0

        for epoch_step, step_examples in enumerate(batches(train_pool, effective_batch_size), start=1):
            model.set_training_mode(True)
            optimizer.zero_grad(set_to_none=True)

            micro_batches = list(batches(step_examples, batch_size))
            step_clips = len(step_examples)
            step_loss_sum = 0.0
            step_tokens = 0
            for micro_batch in micro_batches:
                loss, token_count = model.loss(micro_batch, per_example=True)
                weight = len(micro_batch) / step_clips
                (loss * weight).backward()
                step_loss_sum += loss.detach().item() * len(micro_batch)
                step_tokens += token_count

            grad_norm = torch.nn.utils.clip_grad_norm_(
                all_trainable,
                1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
            scheduler.step()

            step += 1
            clips_seen += step_clips
            tokens_seen += step_tokens
            loss_sum += step_loss_sum
            batch_loss = step_loss_sum / step_clips

            if epoch_step == 1 or epoch_step % 25 == 0 or epoch_step == epoch_steps:
                epoch_loss = loss_sum / max(clips_seen, 1)
                elapsed = max(perf_counter() - start - validation_seconds, 1e-6)
                eta = elapsed / epoch_step * (epoch_steps - epoch_step)
                peak_gib = torch.cuda.max_memory_reserved() / 1024**3
                print(
                    f"[train] epoch={epoch}/{epochs} step={step}/{total_steps} epoch_step={epoch_step}/{epoch_steps} "
                    f"clips={clips_seen}/{len(train_pool)} target_tokens={tokens_seen} batch_loss={batch_loss:.4f} "
                    f"train_loss_avg={epoch_loss:.4f} lora_lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"proj_lr={optimizer.param_groups[1]['lr']:.2e} grad_norm={grad_norm.item():.3f} "
                    f"clips_per_s={clips_seen / elapsed:.2f} peak_reserved_gib={peak_gib:.2f} "
                    f"train_elapsed_s={elapsed:.1f} epoch_train_eta_s={eta:.1f}",
                    flush=True,
                )

            if epoch_step == epoch_steps:
                break

            if eval_every and epoch_step % eval_every == 0:
                torch.cuda.synchronize()
                dev_start = perf_counter()
                run_validation_and_checkpoint(
                    epoch=epoch,
                    cur_step=step,
                    train_loss_avg=loss_sum / max(clips_seen, 1),
                    ckpt_name="latest",
                )
                validation_seconds += perf_counter() - dev_start

        torch.cuda.synchronize()
        train_seconds = max(perf_counter() - start - validation_seconds, 1e-6)
        peak_gib = torch.cuda.max_memory_reserved() / 1024**3
        train_loss_avg = loss_sum / max(clips_seen, 1)
        print(
            f"[train] epoch={epoch} status=done train_loss_avg={train_loss_avg:.4f} "
            f"train_seconds={train_seconds:.2f} clips_per_second={clips_seen / train_seconds:.2f} "
            f"peak_reserved_gib={peak_gib:.2f} cache_hits={model.cache_hits} cache_misses={model.cache_misses}",
            flush=True,
        )

        run_validation_and_checkpoint(
            epoch=epoch,
            cur_step=step,
            train_loss_avg=train_loss_avg,
            ckpt_name=f"epoch-{epoch}",
        )

        if max_steps and step >= max_steps:
            break

    return {
        "run_id": run_id,
        "checkpoint": best_checkpoint,
        "best_alias": f"{run_id}/best",
        "steps": step,
        "constraints_met": best_summary["constraints_met"],
        "qa_loss": best_summary["qa_dev"]["loss"],
        "qa_f1": best_summary["qa_dev"]["token_f1"],
        "dev_wer": best_summary["asr_dev"]["wer"],
        "dev_emotion_acc": best_summary["emotion_dev"]["accuracy"],
        "dev_emotion_macro_acc": best_summary["emotion_dev"]["macro_accuracy"],
    }


@app.local_entrypoint()
def train(
    stage1_checkpoint: str = DEFAULT_STAGE1_CHECKPOINT,
    epochs: int = 1,
    batch_size: int = DEFAULT_BATCH_SIZE,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    lora_lr: float = 2e-4,
    projector_lr: float = 5e-5,
    warmup_ratio: float = 0.05,
    max_steps: int = 0,
    eval_every: int = 250,
    asr_replay: int = 2650,
    emotion_replay: int = 2650,
    qa_dataset: str = DEFAULT_QA_DATASET,
    qa_dev_examples: int = 200,
    asr_dev_examples: int = 128,
    emotion_dev_examples: int = 128,
    preview_examples: int = 32,
    seed: int = 42,
    test_checkpoint: str = "",
    test_examples: int = 0,
    resume_checkpoint: str = "",
):
    if min(epochs, batch_size, grad_accum) < 1:
        raise ValueError("Use positive epochs, batch_size, and grad_accum.")
    if not (isfinite(lora_lr) and lora_lr > 0 and isfinite(projector_lr) and projector_lr > 0):
        raise ValueError("Use finite positive lora_lr and projector_lr.")
    if not (0.0 <= warmup_ratio < 1.0):
        raise ValueError("warmup_ratio must be in [0.0, 1.0).")
    if min(
        max_steps,
        eval_every,
        asr_replay,
        emotion_replay,
        qa_dev_examples,
        asr_dev_examples,
        emotion_dev_examples,
        preview_examples,
        test_examples,
    ) < 0:
        raise ValueError("Counts and step limits must be nonnegative.")

    stage1_pattern = r"[0-9a-f]{12}/(epoch-[1-9][0-9]*|best|latest)\.safetensors"
    if not test_checkpoint and not resume_checkpoint and not re.fullmatch(stage1_pattern, stage1_checkpoint):
        raise ValueError(
            "Pass a valid Stage 1 checkpoint path (e.g. 4929f70165eb/best.safetensors)."
        )
    stage2_pattern = r"[0-9a-f]{12}/(epoch-[1-9][0-9]*|best|latest)"
    if test_checkpoint and not re.fullmatch(stage2_pattern, test_checkpoint):
        raise ValueError("Pass a valid Stage 2 checkpoint directory (e.g. <run_id>/best).")
    if resume_checkpoint and not re.fullmatch(stage2_pattern, resume_checkpoint):
        raise ValueError("Pass a valid Stage 2 checkpoint directory for --resume-checkpoint (e.g. <run_id>/latest).")

    print(
        run.remote(
            stage1_checkpoint=stage1_checkpoint,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            lora_lr=lora_lr,
            projector_lr=projector_lr,
            warmup_ratio=warmup_ratio,
            max_steps=max_steps,
            eval_every=eval_every,
            asr_replay=asr_replay,
            emotion_replay=emotion_replay,
            qa_dataset=qa_dataset,
            qa_dev_examples=qa_dev_examples,
            asr_dev_examples=asr_dev_examples,
            emotion_dev_examples=emotion_dev_examples,
            preview_examples=preview_examples,
            seed=seed,
            test_checkpoint=test_checkpoint,
            test_examples=test_examples,
            resume_checkpoint=resume_checkpoint,
        )
    )
