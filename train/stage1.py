"""Train the gpt-hear speech-to-text projector on Modal."""

from math import ceil
import os
from pathlib import Path
import re
from time import perf_counter
import uuid

import modal


ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/librispeech")
RUNS = Path("/runs")
ENCODER = "nvidia/stt_en_fastconformer_hybrid_large_pc"
DECODER = "Qwen/Qwen3-4B"
PROMPT = "Transcribe this audio. Output only the transcript."
AUDIO_SLOT = "{gpt_hear_audio_embeddings}"
SPLITS = ("train-clean-100", "dev-clean", "test-clean")
SAMPLE_RATE = 16_000
GPU = os.environ.get("GPT_HEAR_GPU", "H100!")
DEFAULT_BATCH_SIZE = 16 if GPU in ("H100", "H100!") else 4
DATA_VOLUME_NAME = os.environ.get("GPT_HEAR_DATA_VOLUME", "gpt-hear-librispeech")

app = modal.App("gpt-hear-stage1")
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
model_volume = modal.Volume.from_name("gpt-hear-model-cache", create_if_missing=True)
run_volume = modal.Volume.from_name("gpt-hear-stage1-runs", create_if_missing=True)
download_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("aria2")
    .add_local_file(ROOT / "data/download_librispeech.sh", "/download_librispeech.sh")
)
training_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "ffmpeg", "libsndfile1", "sox")
    .pip_install(
        "torch==2.7.1", "torchaudio==2.7.1", "transformers==4.51.3",
        "nemo-toolkit[asr]==2.4.0", "safetensors", "soundfile",
    )
    # NeMo 2.4 uses NumPy 1.x. Keep its Arrow-backed dataset stack compatible.
    .pip_install("datasets==3.5.0", "pyarrow==19.0.1")
    .env({"HF_HOME": "/models/huggingface", "NEMO_CACHE_DIR": "/models/nemo"})
)


@app.function(image=download_image, volumes={str(DATA): data_volume}, timeout=7200, max_containers=1)
def prepare_data():
    import subprocess
    import tarfile
    import tempfile

    corpus = DATA / "LibriSpeech"
    if all((corpus / split).is_dir() for split in SPLITS):
        return "All three LibriSpeech splits are ready."

    subprocess.run(["bash", "/download_librispeech.sh", str(DATA)], check=True)
    corpus.mkdir(exist_ok=True)
    for split in SPLITS:
        if (corpus / split).exists():
            continue
        with tempfile.TemporaryDirectory(dir=DATA) as staging:
            with tarfile.open(DATA / f"{split}.tar.gz", "r|gz") as archive:
                archive.extractall(staging, filter="data")
            (Path(staging) / "LibriSpeech" / split).rename(corpus / split)
        data_volume.commit()
    return "All three LibriSpeech splits are ready."


def read_split(path):
    examples = []
    for chapter in sorted(path.glob("*/*/*.trans.txt")):
        for line in chapter.read_text(encoding="utf-8").splitlines():
            clip_id, transcript = line.split(maxsplit=1)
            examples.append((chapter.with_name(f"{clip_id}.flac"), transcript))
    if not examples:
        raise ValueError(f"No transcripts under {path}. Run the prepare entrypoint first.")
    return examples


class Transcriber:
    def __init__(self, prompt=PROMPT):
        import torch
        from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.encoder = EncDecHybridRNNTCTCBPEModel.from_pretrained(
            model_name=ENCODER, map_location="cpu",
        ).cuda().eval().requires_grad_(False)
        # LibriSpeech already matches the NeMo checkpoint's mono 16 kHz input.
        self.encoder.preprocessor.featurizer.dither = 0.0
        self.decoder = AutoModelForCausalLM.from_pretrained(
            DECODER, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        ).cuda().eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(DECODER)
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad = self.tokenizer.pad_token_id
        before, after = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt + "\n{audio}"}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        ).split("{audio}")
        self.before = self.embed(self.tokens(before))
        self.after = self.embed(self.tokens(after))

        audio_width = self.encoder.cfg.encoder.d_model
        self.projector = torch.nn.Linear(audio_width, self.decoder.config.hidden_size, device="cuda")
        torch.nn.init.normal_(self.projector.weight, std=0.02 / (audio_width ** 0.5))
        torch.nn.init.zeros_(self.projector.bias)

    def tokens(self, text):
        return self.torch.tensor(
            self.tokenizer.encode(text, add_special_tokens=False),
            device=self.decoder.device, dtype=self.torch.long,
        )

    def embed(self, ids):
        return self.decoder.get_input_embeddings()(ids)

    def audio_frames(self, examples):
        import soundfile

        torch = self.torch
        waveforms = []
        for path, _ in examples:
            waveform, rate = soundfile.read(path, dtype="float32")
            if rate != SAMPLE_RATE or waveform.ndim != 1:
                raise ValueError(f"Expected mono {SAMPLE_RATE} Hz audio: {path}")
            waveforms.append(torch.from_numpy(waveform))
        device = self.projector.weight.device
        lengths = torch.tensor([len(waveform) for waveform in waveforms], device=device)
        audio = torch.nn.utils.rnn.pad_sequence(waveforms, batch_first=True).to(device)
        with torch.no_grad():
            feats, feat_lengths = self.encoder.preprocessor(input_signal=audio, length=lengths)
            encoded, encoded_lengths = self.encoder.encoder(audio_signal=feats, length=feat_lengths)
        projected = self.projector(encoded.transpose(1, 2).float()).to(self.before.dtype)
        return [frames[:length] for frames, length in zip(projected, encoded_lengths.tolist())]

    def audio_prefixes(self, examples):
        return [self.torch.cat((self.before, frames, self.after)) for frames in self.audio_frames(examples)]

    def audio_chat_prefix(self, messages, audio_frames):
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        chunks = prompt.split(AUDIO_SLOT)
        if len(chunks) != len(audio_frames) + 1:
            raise ValueError("Each spoken chat turn needs exactly one audio input.")
        prefix = []
        for text, frames in zip(chunks[:-1], audio_frames, strict=True):
            prefix.extend((self.embed(self.tokens(text)), frames))
        prefix.append(self.embed(self.tokens(chunks[-1])))
        return self.torch.cat(prefix)

    def loss(self, examples):
        torch = self.torch
        sequences, labels = [], []
        for prefix, (_, reference) in zip(self.audio_prefixes(examples), examples):
            target = self.tokens(reference + "<|im_end|>")
            sequences.append(torch.cat((prefix, self.embed(target))))
            labels.append(torch.cat((target.new_full((len(prefix),), -100), target)))
        padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        targets = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)[:, 1:]
        lengths = torch.tensor([len(sequence) for sequence in sequences], device=padded.device)
        attention = torch.arange(padded.size(1), device=padded.device)[None, :] < lengths[:, None]
        hidden = self.decoder.model(inputs_embeds=padded, attention_mask=attention, use_cache=False).last_hidden_state
        # The previous position predicts each target. Project just those positions to vocabulary logits.
        supervised = targets != -100
        logits = self.decoder.lm_head(hidden[:, :-1][supervised]).float()
        target_tokens = targets[supervised]
        return torch.nn.functional.cross_entropy(logits, target_tokens), target_tokens.numel()

    def transcribe(self, examples, max_new_tokens):
        return self.generate_from_prefixes(self.audio_prefixes(examples), max_new_tokens)

    def generate_from_prefixes(self, prefixes, max_new_tokens):
        torch = self.torch
        max_length = max(map(len, prefixes))
        padded = torch.stack([
            torch.nn.functional.pad(prefix, (0, 0, max_length - len(prefix), 0)) for prefix in prefixes
        ])
        lengths = torch.tensor([len(prefix) for prefix in prefixes], device=padded.device)
        attention = torch.arange(max_length, device=padded.device)[None, :] >= (max_length - lengths[:, None])
        generated = self.decoder.generate(
            inputs_embeds=padded, attention_mask=attention, do_sample=False,
            temperature=None, top_p=None, top_k=None, max_new_tokens=max_new_tokens,
            eos_token_id=self.eos, pad_token_id=self.pad,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)


def normalize(text):
    return " ".join(re.findall(r"[A-Z0-9']+", text.upper().replace("’", "'")))


def score(model, examples, batch_size, label):
    from jiwer import process_words

    substitutions = deletions = insertions = words = tokens = clips = 0
    total_loss = 0.0
    start = perf_counter()
    print(f"{label} status=running clips_total={len(examples)}", flush=True)
    with model.torch.no_grad():
        for batch_number, batch in enumerate(batches(examples, batch_size), start=1):
            loss, count = model.loss(batch)
            total_loss += loss.item() * count
            tokens += count
            result = process_words(
                [normalize(text) for _, text in batch],
                [normalize(text) for text in model.transcribe(batch, max_new_tokens=192)],
            )
            substitutions += result.substitutions
            deletions += result.deletions
            insertions += result.insertions
            words += result.hits + result.substitutions + result.deletions
            clips += len(batch)
            if batch_number % 10 == 0 and clips < len(examples):
                print(f"{label} clips={clips}/{len(examples)} elapsed_s={perf_counter() - start:.1f}", flush=True)

    loss = total_loss / tokens
    wer = (substitutions + deletions + insertions) / words
    print(
        f"{label} status=done loss={loss:.4f} wer={wer:.2%} clips={clips} target_tokens={tokens} "
        f"reference_words={words} substitutions={substitutions} deletions={deletions} "
        f"insertions={insertions} elapsed_s={perf_counter() - start:.1f}",
        flush=True,
    )
    return {"loss": loss, "wer": wer, "reference_words": words,
            "substitutions": substitutions, "deletions": deletions, "insertions": insertions}


def batches(examples, size):
    for start in range(0, len(examples), size):
        yield examples[start:start + size]


@app.function(
    image=training_image, gpu=GPU, timeout=24 * 3600, cpu=4, memory=32768,
    volumes={str(DATA): data_volume, "/models": model_volume, str(RUNS): run_volume},
)
def run(epochs, batch_size, learning_rate, max_steps, dev_examples, seed, test_checkpoint, eval_every):
    import random
    import torch
    from safetensors.torch import load_file, save_file

    corpus = DATA / "LibriSpeech"
    if test_checkpoint:
        dataset = read_split(corpus / "test-clean")
        checkpoint = RUNS / test_checkpoint
        if not checkpoint.is_file():
            raise ValueError(f"Checkpoint does not exist: {test_checkpoint}")
    else:
        dataset = read_split(corpus / "train-clean-100")
        dev = read_split(corpus / "dev-clean")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Transcriber()
    model_volume.commit()

    if test_checkpoint:
        model.projector.load_state_dict(load_file(checkpoint))
        metrics = score(model, dataset, batch_size, f"[test] split=test-clean checkpoint={test_checkpoint}")
        return {"checkpoint": test_checkpoint, "test_examples": len(dataset), **metrics}

    # A fixed random sample avoids drawing every validation clip from the same speaker.
    dev = rng.sample(dev, min(dev_examples, len(dev)))
    optimizer = torch.optim.AdamW(model.projector.parameters(), lr=learning_rate)
    run_id = uuid.uuid4().hex[:12]
    output = RUNS / run_id
    output.mkdir()
    print(
        f"Run {run_id} | GPU={torch.cuda.get_device_name()} | batch_size={batch_size} "
        f"| train={len(dataset)} | dev={len(dev)} | {ENCODER} → {DECODER}",
        flush=True,
    )
    step = 0
    best_wer = float("inf")
    for epoch in range(1, epochs + 1):
        rng.shuffle(dataset)
        epoch_steps = ceil(len(dataset) / batch_size)
        if max_steps:
            epoch_steps = min(epoch_steps, max_steps - step)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        validation_seconds = 0.0
        clips_seen = tokens_seen = 0
        loss_sum = torch.zeros((), device="cuda", dtype=torch.float64)
        for epoch_step, batch in enumerate(batches(dataset, batch_size), start=1):
            optimizer.zero_grad(set_to_none=True)
            loss, token_count = model.loss(batch)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.projector.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            clips_seen += len(batch)
            tokens_seen += token_count
            loss_sum.add_(loss.detach() * token_count)
            if epoch_step == 1 or epoch_step % 25 == 0 or epoch_step == epoch_steps:
                batch_loss = loss.item()
                epoch_loss = loss_sum.item() / tokens_seen
                elapsed = perf_counter() - start - validation_seconds
                eta = elapsed / epoch_step * (epoch_steps - epoch_step)
                peak_gib = torch.cuda.max_memory_reserved() / 1024**3
                print(
                    f"[train] epoch={epoch}/{epochs} step={step} epoch_step={epoch_step}/{epoch_steps} "
                    f"clips={clips_seen}/{len(dataset)} target_tokens={tokens_seen} batch_loss={batch_loss:.4f} "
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
                score(model, dev, batch_size, f"[dev] split=dev-clean epoch={epoch} step={step}")
                validation_seconds += perf_counter() - dev_start

        torch.cuda.synchronize()
        train_seconds = perf_counter() - start - validation_seconds
        peak_gib = torch.cuda.max_memory_reserved() / 1024**3
        print(
            f"[train] epoch={epoch} status=done train_loss_avg={loss_sum.item() / tokens_seen:.4f} "
            f"train_seconds={train_seconds:.2f} clips_per_second={clips_seen / train_seconds:.2f} "
            f"peak_reserved_gib={peak_gib:.2f}",
            flush=True,
        )

        latest = output / f"epoch-{epoch}.safetensors"
        save_file(
            {key: value.detach().cpu() for key, value in model.projector.state_dict().items()},
            latest, metadata={"encoder": ENCODER, "decoder": DECODER, "prompt": PROMPT},
        )
        run_volume.commit()
        relative_checkpoint = latest.relative_to(RUNS).as_posix()
        print(f"[checkpoint] epoch={epoch} step={step} path={relative_checkpoint}", flush=True)
        metrics = score(model, dev, batch_size, f"[dev] split=dev-clean epoch={epoch} step={step}")
        if metrics["wer"] < best_wer:
            best_wer = metrics["wer"]
            best = relative_checkpoint
        if max_steps and step >= max_steps:
            break
    return {"checkpoint": best, "steps": step, "dev_wer": best_wer}


@app.local_entrypoint()
def prepare():
    print(prepare_data.remote())


@app.local_entrypoint()
def train(
    epochs: int = 1, batch_size: int = DEFAULT_BATCH_SIZE, learning_rate: float = 3e-4,
    max_steps: int = 0, dev_examples: int = 128, seed: int = 42, test_checkpoint: str = "",
    eval_every: int = 250,
):
    if min(epochs, batch_size, dev_examples) < 1 or not learning_rate > 0 or min(max_steps, eval_every) < 0:
        raise ValueError("Use positive epochs, batch size, dev examples and learning rate, and nonnegative step limits.")
    if test_checkpoint and not re.fullmatch(r"[0-9a-f]{12}/epoch-[1-9][0-9]*\.safetensors", test_checkpoint):
        raise ValueError("Pass the relative checkpoint path printed by the training run.")
    print(run.remote(epochs, batch_size, learning_rate, max_steps, dev_examples, seed, test_checkpoint, eval_every))
