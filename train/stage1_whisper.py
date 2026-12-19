"""Train the gpt-hear Phase 1 Stage 1 Whisper-large-v3 + Qwen3-4B projector on Modal.

Aligns frozen Whisper-large-v3 audio representations to frozen Qwen3-4B via a
4x temporal downsampler (50 Hz -> 12.5 Hz) and 2-layer MLP projector, trained
jointly on LibriSpeech ASR and speaker-disjoint CREMA-D speech emotion recognition.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
from math import ceil, cos, pi
import os
from pathlib import Path
import random
import re
import shutil
from time import perf_counter
import uuid

import modal


ROOT = Path(__file__).resolve().parents[1]
LIBRISPEECH_DIR = Path("/librispeech")
EMOTION_DIR = Path("/emotion")
RUNS_DIR = Path("/runs")

ENCODER = "openai/whisper-large-v3"
DECODER = "Qwen/Qwen3-4B"
DOWNSAMPLE_FACTOR = 4
SAMPLE_RATE = 16_000

ASR_PROMPT = "Transcribe this audio. Output only the transcript."
EMOTION_PROMPT = "What emotion is the speaker expressing? Answer with one word."
TASK_PROMPTS = {
    "asr": ASR_PROMPT,
    "emotion": EMOTION_PROMPT,
}
AUDIO_SLOT = "{gpt_hear_audio_embeddings}"

LIBRISPEECH_SPLITS = ("train-clean-100", "dev-clean", "test-clean")
CREMA_HF_DATASET = "cfahlgren1/crema-d"
CREMA_EMOTION_MAP = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}
EMOTION_LABELS = tuple(sorted(CREMA_EMOTION_MAP.values()))

GPU = os.environ.get("GPT_HEAR_GPU", "A100-80GB")
DEFAULT_BATCH_SIZE = 16 if GPU in ("H100", "H100!", "A100-80GB") else 4
LIBRISPEECH_VOLUME_NAME = os.environ.get("GPT_HEAR_DATA_VOLUME", "gpt-hear-librispeech")
EMOTION_VOLUME_NAME = os.environ.get("GPT_HEAR_EMOTION_VOLUME", "gpt-hear-emotion-data")
RUNS_VOLUME_NAME = os.environ.get("GPT_HEAR_STAGE1_WHISPER_VOLUME", "gpt-hear-stage1-whisper-runs")

app = modal.App("gpt-hear-stage1-whisper")
librispeech_volume = modal.Volume.from_name(LIBRISPEECH_VOLUME_NAME, create_if_missing=True)
emotion_volume = modal.Volume.from_name(EMOTION_VOLUME_NAME, create_if_missing=True)
model_volume = modal.Volume.from_name("gpt-hear-model-cache", create_if_missing=True)
run_volume = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True)

emotion_prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "datasets==3.5.0",
        "pyarrow==19.0.1",
        "soundfile",
        "scipy",
        "numpy",
    )
    .env({"HF_HOME": "/models/huggingface"})
)

training_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.7.1",
        "torchaudio==2.7.1",
        "transformers==4.51.3",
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


def parse_crema_filename(filename: str) -> tuple[str, str]:
    """Parse (actor_id, standardized_emotion) from a CREMA-D filename like 1001_DFA_ANG_XX.wav."""
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Unexpected CREMA-D filename format: {filename}")
    actor_id, _, emotion_code, _ = parts[0], parts[1], parts[2].upper(), parts[3]
    if emotion_code not in CREMA_EMOTION_MAP:
        raise ValueError(f"Unknown CREMA-D emotion code {emotion_code!r} in {filename}")
    return actor_id, CREMA_EMOTION_MAP[emotion_code]


@app.function(
    image=emotion_prep_image,
    volumes={str(EMOTION_DIR): emotion_volume, "/models": model_volume},
    timeout=3600,
    cpu=4,
    memory=16384,
    max_containers=1,
)
def prepare_emotion_data(seed: int = 42, force: bool = False):
    """Download CREMA-D from HF Parquet and write speaker-disjoint 16 kHz mono FLAC + JSONL manifests."""
    from datasets import Audio, load_dataset
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile

    root = EMOTION_DIR / "crema_d"
    clips_dir = root / "clips"
    manifests = {split: root / f"{split}.jsonl" for split in ("train", "dev", "test")}
    meta_path = root / "meta.json"

    if not force and meta_path.is_file() and all(path.is_file() for path in manifests.values()):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {"status": "already_prepared", **meta}

    clips_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prepare_emotion] loading dataset={CREMA_HF_DATASET} (parquet, no dataset script)", flush=True)
    dataset = load_dataset(CREMA_HF_DATASET, split="train")
    dataset = dataset.cast_column("audio", Audio(decode=False))

    records_by_actor: dict[str, list[dict]] = {}
    skipped = 0
    for idx, row in enumerate(dataset):
        source_file = row.get("source_file") or (row["audio"].get("path") if isinstance(row["audio"], dict) else "")
        actor_id, label = parse_crema_filename(source_file)

        # Cross-check against dataset metadata columns when present.
        if row.get("actor_id") and str(row["actor_id"]) != actor_id:
            raise ValueError(f"Actor mismatch for {source_file}: filename={actor_id}, column={row['actor_id']}")
        if row.get("emotion_code") and CREMA_EMOTION_MAP.get(str(row["emotion_code"]).upper()) != label:
            raise ValueError(f"Emotion mismatch for {source_file}: filename={label}, column={row['emotion_code']}")

        audio_info = row["audio"]
        audio_bytes = audio_info.get("bytes")
        if audio_bytes is not None:
            waveform, rate = soundfile.read(io.BytesIO(audio_bytes), dtype="float32")
        elif audio_info.get("path"):
            waveform, rate = soundfile.read(audio_info["path"], dtype="float32")
        else:
            skipped += 1
            continue

        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if rate != SAMPLE_RATE:
            waveform = resample_poly(waveform, SAMPLE_RATE, rate).astype(np.float32)
        if len(waveform) == 0:
            skipped += 1
            continue

        stem = Path(source_file).stem
        rel_path = f"clips/{stem}.flac"
        out_path = root / rel_path
        if force or not out_path.is_file():
            soundfile.write(out_path, waveform, SAMPLE_RATE, format="FLAC")

        records_by_actor.setdefault(actor_id, []).append({
            "path": rel_path,
            "label": label,
            "actor_id": actor_id,
            "sentence": row.get("sentence", ""),
            "intensity": row.get("emotion_intensity", ""),
            "source": "crema_d",
            "duration_s": round(len(waveform) / SAMPLE_RATE, 3),
        })

        if (idx + 1) % 1000 == 0 or idx + 1 == len(dataset):
            print(f"[prepare_emotion] processed={idx + 1}/{len(dataset)} skipped={skipped}", flush=True)

    actors = sorted(records_by_actor.keys())
    rng = random.Random(seed)
    rng.shuffle(actors)

    n_actors = len(actors)
    n_test = max(1, round(n_actors * 0.10))
    n_dev = max(1, round(n_actors * 0.10))
    n_train = n_actors - n_dev - n_test

    split_actors = {
        "train": sorted(actors[:n_train]),
        "dev": sorted(actors[n_train:n_train + n_dev]),
        "test": sorted(actors[n_train + n_dev:]),
    }

    # Guarantee strict speaker disjointness across all splits.
    assert set(split_actors["train"]).isdisjoint(split_actors["dev"])
    assert set(split_actors["train"]).isdisjoint(split_actors["test"])
    assert set(split_actors["dev"]).isdisjoint(split_actors["test"])

    split_stats = {}
    for split, actor_list in split_actors.items():
        split_records = []
        for actor_id in actor_list:
            split_records.extend(sorted(records_by_actor[actor_id], key=lambda item: item["path"]))
        with manifests[split].open("w", encoding="utf-8") as handle:
            for record in split_records:
                handle.write(json.dumps(record) + "\n")
        label_counts = dict(sorted(Counter(record["label"] for record in split_records).items()))
        split_stats[split] = {
            "clips": len(split_records),
            "actors": len(actor_list),
            "actor_ids": actor_list,
            "label_counts": label_counts,
        }

    meta = {
        "dataset": CREMA_HF_DATASET,
        "sample_rate": SAMPLE_RATE,
        "seed": seed,
        "skipped": skipped,
        "labels": list(EMOTION_LABELS),
        "splits": split_stats,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    emotion_volume.commit()
    model_volume.commit()
    print(
        f"[prepare_emotion] status=done train={split_stats['train']['clips']} ({split_stats['train']['actors']} actors) "
        f"dev={split_stats['dev']['clips']} ({split_stats['dev']['actors']} actors) "
        f"test={split_stats['test']['clips']} ({split_stats['test']['actors']} actors)",
        flush=True,
    )
    return {"status": "prepared", **meta}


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
                )
            )
    if not examples:
        raise ValueError(f"No LibriSpeech transcripts under {path}. Run train/stage1.py::prepare first.")
    return examples


def read_emotion_split(root: Path, split: str) -> list[Example]:
    manifest = root / f"{split}.jsonl"
    if not manifest.is_file():
        raise ValueError(f"Missing emotion manifest {manifest}. Run prepare_emotion first.")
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
            )
        )
    if not examples:
        raise ValueError(f"No emotion examples in {manifest}.")
    return examples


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


class WhisperHearingModel:
    """Frozen Whisper-large-v3 encoder + trainable 4x MLP projector + frozen Qwen3-4B."""

    def __init__(self, downsample_factor: int = DOWNSAMPLE_FACTOR, cache_dir: Path | None = Path("/tmp/whisper_feature_cache")):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, WhisperFeatureExtractor, WhisperModel

        self.torch = torch
        self.downsample_factor = downsample_factor
        self.cache_dir = cache_dir
        self.cache_hits = 0
        self.cache_misses = 0
        self._cache_writes = 0
        self._cache_disk_full = False
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        whisper = WhisperModel.from_pretrained(ENCODER, torch_dtype=torch.bfloat16)
        self.encoder = whisper.encoder.cuda().eval().requires_grad_(False)
        self.encoder_dim = whisper.config.d_model
        del whisper

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(ENCODER)
        # Whisper mel hop is 160 samples (100 Hz) and encoder conv2 has stride 2 -> 320 samples/frame (50 Hz).
        self.samples_per_encoder_frame = self.feature_extractor.hop_length * 2

        self.decoder = AutoModelForCausalLM.from_pretrained(
            DECODER,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).cuda().eval().requires_grad_(False)
        self.decoder_dim = self.decoder.config.hidden_size
        self.tokenizer = AutoTokenizer.from_pretrained(DECODER)
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad = self.tokenizer.pad_token_id

        self.prompt_embeds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for task, prompt in TASK_PROMPTS.items():
            before, after = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt + "\n{audio}"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ).split("{audio}")
            self.prompt_embeds[task] = (self.embed(self.tokens(before)), self.embed(self.tokens(after)))

        self.projector = build_projector(
            encoder_dim=self.encoder_dim,
            decoder_dim=self.decoder_dim,
            downsample_factor=downsample_factor,
        ).cuda()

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
        trimmed: list[torch.Tensor | None] = [None] * len(examples)
        misses: list[tuple[int, Example, Path | None]] = []

        for idx, example in enumerate(examples):
            cpath = self._cache_path(example.path)
            if cpath is not None and cpath.is_file():
                try:
                    cached = torch.load(cpath, map_location=device, weights_only=True)
                    trimmed[idx] = cached.float()
                    self.cache_hits += 1
                    continue
                except Exception:
                    pass
            misses.append((idx, example, cpath))

        if misses:
            waveforms = []
            true_frame_counts = []
            max_samples = self.feature_extractor.n_samples
            max_encoder_frames = self.encoder.config.max_source_positions

            for _, example, _ in misses:
                waveform, rate = soundfile.read(example.path, dtype="float32")
                if rate != SAMPLE_RATE or waveform.ndim != 1:
                    raise ValueError(f"Expected mono {SAMPLE_RATE} Hz audio: {example.path} (got rate={rate}, ndim={waveform.ndim})")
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
        for text, frames in zip(chunks[:-1], audio_frames, strict=True):
            prefix.extend((self.embed(self.tokens(text)), frames))
        prefix.append(self.embed(self.tokens(chunks[-1])))
        return self.torch.cat(prefix, dim=0)

    def loss(self, examples: list[Example], per_example: bool = False):
        torch = self.torch
        sequences, labels = [], []
        for prefix, example in zip(self.audio_prefixes(examples), examples, strict=True):
            target = self.tokens(example.target + "<|im_end|>")
            sequences.append(torch.cat((prefix, self.embed(target)), dim=0))
            labels.append(torch.cat((target.new_full((len(prefix),), -100), target)))
        padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        targets = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)[:, 1:]
        lengths = torch.tensor([len(sequence) for sequence in sequences], device=padded.device)
        attention = torch.arange(padded.size(1), device=padded.device)[None, :] < lengths[:, None]
        hidden = self.decoder.model(inputs_embeds=padded, attention_mask=attention, use_cache=False).last_hidden_state
        supervised = targets != -100
        logits = self.decoder.lm_head(hidden[:, :-1][supervised]).float()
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


def batches(examples: list[Example], size: int):
    for start in range(0, len(examples), size):
        yield examples[start:start + size]


def score_asr(model: WhisperHearingModel, examples: list[Example], batch_size: int, label: str) -> dict:
    from jiwer import process_words

    substitutions = deletions = insertions = words = tokens = clips = 0
    total_loss = 0.0
    start = perf_counter()
    print(f"{label} status=running clips_total={len(examples)}", flush=True)
    model.projector.eval()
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


def score_emotion(model: WhisperHearingModel, examples: list[Example], batch_size: int, label: str) -> dict:
    tokens = clips = correct = unknown = 0
    total_loss = 0.0
    class_correct: Counter[str] = Counter()
    class_total: Counter[str] = Counter()
    start = perf_counter()
    print(f"{label} status=running clips_total={len(examples)}", flush=True)
    model.projector.eval()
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


def checkpoint_metadata(model: WhisperHearingModel) -> dict[str, str]:
    return {
        "encoder": ENCODER,
        "decoder": DECODER,
        "downsample_factor": str(model.downsample_factor),
        "encoder_dim": str(model.encoder_dim),
        "decoder_dim": str(model.decoder_dim),
        "asr_prompt": ASR_PROMPT,
        "emotion_prompt": EMOTION_PROMPT,
        "emotion_labels": ",".join(EMOTION_LABELS),
    }


@app.function(
    image=training_image,
    gpu=GPU,
    timeout=24 * 3600,
    cpu=4,
    memory=32768,
    volumes={
        str(LIBRISPEECH_DIR): librispeech_volume,
        str(EMOTION_DIR): emotion_volume,
        "/models": model_volume,
        str(RUNS_DIR): run_volume,
    },
)
def run(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    max_steps: int,
    dev_examples: int,
    emotion_dev_examples: int,
    emotion_oversample: int,
    warmup_ratio: float,
    seed: int,
    test_checkpoint: str,
    test_examples: int,
    eval_every: int,
    resume_checkpoint: str = "",
):
    import torch
    from safetensors.torch import load_file, save_file

    librispeech_root = LIBRISPEECH_DIR / "LibriSpeech"
    emotion_root = EMOTION_DIR / "crema_d"

    torch.manual_seed(seed)
    rng = random.Random(seed)

    if test_checkpoint:
        checkpoint_path = RUNS_DIR / test_checkpoint
        if not checkpoint_path.is_file():
            raise ValueError(f"Checkpoint does not exist: {test_checkpoint}")
        asr_test = read_librispeech_split(librispeech_root / "test-clean")
        emo_test = read_emotion_split(emotion_root, "test")
        if test_examples > 0:
            asr_test = rng.sample(asr_test, min(test_examples, len(asr_test)))
            emo_test = rng.sample(emo_test, min(test_examples, len(emo_test)))
        model = WhisperHearingModel()
        model_volume.commit()
        model.projector.load_state_dict(load_file(checkpoint_path))
        asr_metrics = score_asr(model, asr_test, batch_size, f"[test-asr] split=test-clean checkpoint={test_checkpoint}")
        emo_metrics = score_emotion(model, emo_test, batch_size, f"[test-emotion] split=crema_d/test checkpoint={test_checkpoint}")
        return {
            "checkpoint": test_checkpoint,
            "asr_test": asr_metrics,
            "emotion_test": emo_metrics,
        }

    asr_train = read_librispeech_split(librispeech_root / "train-clean-100")
    asr_dev_full = read_librispeech_split(librispeech_root / "dev-clean")
    emo_train = read_emotion_split(emotion_root, "train")
    emo_dev_full = read_emotion_split(emotion_root, "dev")

    asr_dev = rng.sample(asr_dev_full, min(dev_examples, len(asr_dev_full)))
    if emotion_dev_examples < 0:
        emo_dev = list(emo_dev_full)
    else:
        emo_limit = emotion_dev_examples if emotion_dev_examples > 0 else dev_examples
        emo_dev = rng.sample(emo_dev_full, min(emo_limit, len(emo_dev_full)))

    model = WhisperHearingModel()
    model_volume.commit()
    if resume_checkpoint:
        resume_path = RUNS_DIR / resume_checkpoint
        if not resume_path.is_file():
            raise ValueError(f"Resume checkpoint does not exist: {resume_checkpoint}")
        model.projector.load_state_dict(load_file(resume_path))
        print(f"[resume] loaded projector weights from {resume_checkpoint}", flush=True)

    trainable_params = sum(p.numel() for p in model.projector.parameters() if p.requires_grad)
    train_pool = list(asr_train) + list(emo_train) * emotion_oversample
    steps_per_epoch = ceil(len(train_pool) / batch_size)
    total_steps = min(steps_per_epoch * epochs, max_steps) if max_steps else steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio) if total_steps > 1 else 0

    optimizer = torch.optim.AdamW(model.projector.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: lr_multiplier(s, total_steps, warmup_steps),
    )

    run_id = uuid.uuid4().hex[:12]
    output = RUNS_DIR / run_id
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"

    emo_effective = len(emo_train) * emotion_oversample
    emo_share = emo_effective / max(len(train_pool), 1)
    run_config = {
        "run_id": run_id,
        "gpu": torch.cuda.get_device_name(),
        "encoder": ENCODER,
        "decoder": DECODER,
        "downsample_factor": model.downsample_factor,
        "encoder_dim": model.encoder_dim,
        "decoder_dim": model.decoder_dim,
        "trainable_params": trainable_params,
        "asr_prompt": ASR_PROMPT,
        "emotion_prompt": EMOTION_PROMPT,
        "emotion_labels": list(EMOTION_LABELS),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_steps": max_steps,
            "dev_examples": len(asr_dev),
            "emotion_dev_examples": len(emo_dev),
            "emotion_oversample": emotion_oversample,
            "warmup_ratio": warmup_ratio,
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "seed": seed,
            "eval_every": eval_every,
        },
        "data": {
            "asr_train": len(asr_train),
            "asr_dev": len(asr_dev),
            "emotion_train_unique": len(emo_train),
            "emotion_train_effective": emo_effective,
            "emotion_share": round(emo_share, 4),
            "emotion_dev": len(emo_dev),
        },
        "history": [],
    }
    config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    run_volume.commit()

    print(
        f"Run {run_id} | GPU={torch.cuda.get_device_name()} | batch_size={batch_size} "
        f"| trainable_params={trainable_params:,} | train={len(train_pool)} "
        f"(asr={len(asr_train)}, emotion={emo_effective} [{emo_share:.1%}]) "
        f"| dev=(asr={len(asr_dev)}, emotion={len(emo_dev)}) | {ENCODER} (4x MLP) -> {DECODER}",
        flush=True,
    )

    step = 0
    best_score = float("-inf")
    best_checkpoint = ""
    best_summary: dict = {}

    for epoch in range(1, epochs + 1):
        rng.shuffle(train_pool)
        epoch_steps = ceil(len(train_pool) / batch_size)
        if max_steps:
            epoch_steps = min(epoch_steps, max_steps - step)
        if epoch_steps <= 0:
            break

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        validation_seconds = 0.0
        clips_seen = tokens_seen = 0
        loss_sum = torch.zeros((), device="cuda", dtype=torch.float64)

        for epoch_step, batch in enumerate(batches(train_pool, batch_size), start=1):
            model.projector.train()
            optimizer.zero_grad(set_to_none=True)
            loss, token_count = model.loss(batch, per_example=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.projector.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            step += 1
            clips_seen += len(batch)
            tokens_seen += token_count
            loss_sum.add_(loss.detach() * len(batch))

            if epoch_step == 1 or epoch_step % 25 == 0 or epoch_step == epoch_steps:
                batch_loss = loss.item()
                epoch_loss = loss_sum.item() / max(clips_seen, 1)
                elapsed = max(perf_counter() - start - validation_seconds, 1e-6)
                eta = elapsed / epoch_step * (epoch_steps - epoch_step)
                peak_gib = torch.cuda.max_memory_reserved() / 1024**3
                print(
                    f"[train] epoch={epoch}/{epochs} step={step}/{total_steps} epoch_step={epoch_step}/{epoch_steps} "
                    f"clips={clips_seen}/{len(train_pool)} target_tokens={tokens_seen} batch_loss={batch_loss:.4f} "
                    f"train_loss_avg={epoch_loss:.4f} lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"grad_norm={grad_norm.item():.3f} clips_per_s={clips_seen / elapsed:.2f} "
                    f"peak_reserved_gib={peak_gib:.2f} train_elapsed_s={elapsed:.1f} epoch_train_eta_s={eta:.1f}",
                    flush=True,
                )

            if epoch_step == epoch_steps:
                break

            if eval_every and epoch_step % eval_every == 0:
                torch.cuda.synchronize()
                dev_start = perf_counter()
                asr_metrics = score_asr(model, asr_dev, batch_size, f"[dev-asr] split=dev-clean epoch={epoch} step={step}")
                emo_metrics = score_emotion(model, emo_dev, batch_size, f"[dev-emotion] split=crema_d/dev epoch={epoch} step={step}")
                # Save mid-epoch latest checkpoint and update best if improved so progress is never lost.
                state = {key: value.detach().cpu() for key, value in model.projector.state_dict().items()}
                meta = checkpoint_metadata(model)
                latest_path = output / "latest.safetensors"
                save_file(state, latest_path, metadata={**meta, "epoch": str(epoch), "step": str(step)})
                rel_latest = latest_path.relative_to(RUNS_DIR).as_posix()
                combined_score = emo_metrics["accuracy"] - asr_metrics["wer"]
                if combined_score > best_score:
                    best_score = combined_score
                    best_checkpoint = rel_latest
                    best_summary = {
                        "epoch": epoch,
                        "step": step,
                        "checkpoint": rel_latest,
                        "train_loss_avg": round(loss_sum.item() / max(clips_seen, 1), 4),
                        "asr_dev": asr_metrics,
                        "emotion_dev": emo_metrics,
                        "combined_score": round(combined_score, 4),
                    }
                    best_path = output / "best.safetensors"
                    save_file(state, best_path, metadata={**meta, "source_checkpoint": rel_latest, "step": str(step)})
                    run_config["best"] = {
                        "checkpoint": rel_latest,
                        "best_alias": best_path.relative_to(RUNS_DIR).as_posix(),
                        "epoch": epoch,
                        "step": step,
                        "combined_score": round(combined_score, 4),
                        "dev_wer": asr_metrics["wer"],
                        "dev_emotion_acc": emo_metrics["accuracy"],
                        "dev_emotion_macro_acc": emo_metrics["macro_accuracy"],
                    }
                    print(
                        f"[best] epoch={epoch} step={step} checkpoint={rel_latest} "
                        f"dev_wer={asr_metrics['wer']:.2%} dev_emotion_acc={emo_metrics['accuracy']:.2%} "
                        f"combined_score={combined_score:.4f}",
                        flush=True,
                    )
                config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
                run_volume.commit()
                validation_seconds += perf_counter() - dev_start

        torch.cuda.synchronize()
        train_seconds = max(perf_counter() - start - validation_seconds, 1e-6)
        peak_gib = torch.cuda.max_memory_reserved() / 1024**3
        train_loss_avg = loss_sum.item() / max(clips_seen, 1)
        print(
            f"[train] epoch={epoch} status=done train_loss_avg={train_loss_avg:.4f} "
            f"train_seconds={train_seconds:.2f} clips_per_second={clips_seen / train_seconds:.2f} "
            f"peak_reserved_gib={peak_gib:.2f} cache_hits={model.cache_hits} cache_misses={model.cache_misses}",
            flush=True,
        )

        latest = output / f"epoch-{epoch}.safetensors"
        state = {key: value.detach().cpu() for key, value in model.projector.state_dict().items()}
        meta = checkpoint_metadata(model)
        save_file(state, latest, metadata=meta)
        relative_checkpoint = latest.relative_to(RUNS_DIR).as_posix()
        print(f"[checkpoint] epoch={epoch} step={step} path={relative_checkpoint}", flush=True)

        asr_metrics = score_asr(model, asr_dev, batch_size, f"[dev-asr] split=dev-clean epoch={epoch} step={step}")
        emo_metrics = score_emotion(model, emo_dev, batch_size, f"[dev-emotion] split=crema_d/dev epoch={epoch} step={step}")

        # Composite score balances both Stage 1 exit criteria (higher emotion accuracy, lower ASR WER).
        combined_score = emo_metrics["accuracy"] - asr_metrics["wer"]
        epoch_record = {
            "epoch": epoch,
            "step": step,
            "checkpoint": relative_checkpoint,
            "train_loss_avg": round(train_loss_avg, 4),
            "asr_dev": asr_metrics,
            "emotion_dev": emo_metrics,
            "combined_score": round(combined_score, 4),
        }
        run_config["history"].append(epoch_record)

        if combined_score > best_score:
            best_score = combined_score
            best_checkpoint = relative_checkpoint
            best_summary = epoch_record
            best_path = output / "best.safetensors"
            save_file(state, best_path, metadata={**meta, "source_checkpoint": relative_checkpoint})
            run_config["best"] = {
                "checkpoint": relative_checkpoint,
                "best_alias": best_path.relative_to(RUNS_DIR).as_posix(),
                "combined_score": round(combined_score, 4),
                "dev_wer": asr_metrics["wer"],
                "dev_emotion_acc": emo_metrics["accuracy"],
                "dev_emotion_macro_acc": emo_metrics["macro_accuracy"],
            }
            print(
                f"[best] epoch={epoch} step={step} checkpoint={relative_checkpoint} "
                f"dev_wer={asr_metrics['wer']:.2%} dev_emotion_acc={emo_metrics['accuracy']:.2%} "
                f"combined_score={combined_score:.4f}",
                flush=True,
            )

        config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
        run_volume.commit()

        if max_steps and step >= max_steps:
            break

    return {
        "run_id": run_id,
        "checkpoint": best_checkpoint,
        "best_alias": f"{run_id}/best.safetensors",
        "steps": step,
        "dev_wer": best_summary["asr_dev"]["wer"],
        "dev_emotion_acc": best_summary["emotion_dev"]["accuracy"],
        "dev_emotion_macro_acc": best_summary["emotion_dev"]["macro_accuracy"],
        "combined_score": best_summary["combined_score"],
    }


@app.local_entrypoint()
def prepare_emotion(seed: int = 42, force: bool = False):
    print(prepare_emotion_data.remote(seed=seed, force=force))


@app.local_entrypoint()
def train(
    epochs: int = 3,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = 3e-4,
    max_steps: int = 0,
    dev_examples: int = 128,
    emotion_dev_examples: int = 0,
    emotion_oversample: int = 2,
    warmup_ratio: float = 0.05,
    seed: int = 42,
    test_checkpoint: str = "",
    test_examples: int = 0,
    eval_every: int = 250,
    resume_checkpoint: str = "",
):
    if min(epochs, batch_size, dev_examples) < 1 or not learning_rate > 0:
        raise ValueError("Use positive epochs, batch_size, dev_examples, and learning_rate.")
    if min(max_steps, eval_every, emotion_oversample, test_examples) < 0:
        raise ValueError("Use nonnegative max_steps, eval_every, emotion_oversample, and test_examples.")
    if not (0.0 <= warmup_ratio < 1.0):
        raise ValueError("warmup_ratio must be in [0.0, 1.0).")
    ckpt_pattern = r"[0-9a-f]{12}/(epoch-[1-9][0-9]*|best|latest)\.safetensors"
    if test_checkpoint and not re.fullmatch(ckpt_pattern, test_checkpoint):
        raise ValueError("Pass the relative checkpoint path printed by the training run (e.g. <run_id>/best.safetensors).")
    if resume_checkpoint and not re.fullmatch(ckpt_pattern, resume_checkpoint):
        raise ValueError("Pass a valid relative checkpoint path for --resume-checkpoint.")
    print(
        run.remote(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            max_steps=max_steps,
            dev_examples=dev_examples,
            emotion_dev_examples=emotion_dev_examples,
            emotion_oversample=emotion_oversample,
            warmup_ratio=warmup_ratio,
            seed=seed,
            test_checkpoint=test_checkpoint,
            test_examples=test_examples,
            eval_every=eval_every,
            resume_checkpoint=resume_checkpoint,
        )
    )
