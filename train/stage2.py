"""Train the Stage 1 audio projector to answer spoken questions on Modal."""

from collections import Counter
import json
from math import isfinite
import os
from pathlib import Path
import random
import re
from time import perf_counter
import uuid

import modal

from data.prepare_stage2_train import MAX_TARGET_TOKENS, dataset_name, prepare as prepare_dataset
from train.stage1 import DECODER, ENCODER, Transcriber, batches, training_image


DATA = Path("/voiceassistant")
STAGE1 = Path("/stage1")
RUNS = Path("/stage2")
STAGE1_CHECKPOINT = "1125ba8ef374/epoch-1.safetensors"
ANSWER_PROMPT = "Answer the question or follow the instruction in this audio."
GPU = os.environ.get("GPT_HEAR_GPU", "H100!")
DEFAULT_BATCH_SIZE = 16 if GPU in {"H100", "H100!"} else 4

app = modal.App("gpt-hear-stage2")
data_volume = modal.Volume.from_name("gpt-hear-stage2-data", create_if_missing=True)
models = modal.Volume.from_name("gpt-hear-model-cache")
stage1_runs = modal.Volume.from_name("gpt-hear-stage1-runs")
stage2_runs = modal.Volume.from_name("gpt-hear-stage2-runs", create_if_missing=True)

# Mount only source packages. The local data directory also contains ignored corpora.
ROOT = Path(__file__).resolve().parents[1]
source_files = ("prepare_stage2_train.py", "prepare_stage2_eval.py")
preparation_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1")
    .pip_install("pyarrow==19.0.1", "huggingface-hub==0.36.2", "tokenizers==0.21.4", "scipy", "soundfile")
    .env({"HF_HUB_DOWNLOAD_TIMEOUT": "60"})
    .add_local_python_source("train")
)
gpu_image = training_image.add_local_python_source("train")
for filename in source_files:
    preparation_image = preparation_image.add_local_file(ROOT / "data" / filename, f"/root/data/{filename}")
    gpu_image = gpu_image.add_local_file(ROOT / "data" / filename, f"/root/data/{filename}")


@app.function(image=preparation_image, volumes={str(DATA): data_volume}, timeout=4 * 3600, cpu=4, memory=12288, max_containers=1)
def prepare_data(train_examples, dev_examples, seed):
    summary = prepare_dataset(DATA, train_examples, dev_examples, seed, DECODER)
    data_volume.commit()
    return summary


def read_split(dataset, name, expected_examples):
    manifest = dataset / f"{name}.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Run the Stage 2 prepare entrypoint first.")
    with manifest.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if len(rows) != expected_examples:
        raise ValueError(f"Expected {expected_examples} examples in {manifest}, found {len(rows)}.")
    return [(dataset / row["audio_path"], row["answer"]) for row in rows], rows


def token_f1(answer, reference):
    words = Counter(re.findall(r"\w+", answer.casefold()))
    expected = Counter(re.findall(r"\w+", reference.casefold()))
    total = sum(words.values()) + sum(expected.values())
    return 2 * sum((words & expected).values()) / total if total else 0.0


def validate(model, dev, dev_rows, batch_size, preview_examples, path):
    total_loss = token_count = 0
    with model.torch.no_grad():
        for batch in batches(dev, batch_size):
            loss, count = model.loss(batch)
            total_loss += loss.item() * count
            token_count += count
        predictions = [
            prediction.strip()
            for batch in batches(dev[:preview_examples], batch_size)
            for prediction in model.transcribe(batch, max_new_tokens=MAX_TARGET_TOKENS)
        ]
    overlap = []
    with path.open("w", encoding="utf-8") as output:
        for row, prediction in zip(dev_rows, predictions):
            overlap.append(token_f1(prediction, row["answer"]))
            output.write(json.dumps({
                "id": row["id"], "question": row["question"], "reference": row["answer"], "prediction": prediction,
            }, ensure_ascii=False) + "\n")
    return {
        "dev_loss": total_loss / token_count,
        "dev_examples": len(dev),
        "generated_examples": len(predictions),
        "dev_token_f1": sum(overlap) / len(overlap) if overlap else None,
    }


@app.function(
    image=gpu_image, gpu=GPU, timeout=24 * 3600, cpu=4, memory=32768,
    volumes={str(DATA): data_volume, "/models": models, str(STAGE1): stage1_runs, str(RUNS): stage2_runs},
)
def run(checkpoint, train_examples, dev_examples, seed, batch_size, learning_rate, max_steps, dev_limit, preview_examples):
    import torch
    from safetensors.torch import load_file, save_file

    data_volume.reload()
    stage1_runs.reload()
    dataset = DATA / dataset_name(train_examples, dev_examples, seed)
    train, _ = read_split(dataset, "train", train_examples)
    dev, dev_rows = read_split(dataset, "dev", dev_examples)
    if dev_limit:
        dev, dev_rows = dev[:dev_limit], dev_rows[:dev_limit]
    source = STAGE1 / checkpoint
    if not source.is_file():
        raise FileNotFoundError(f"Stage 1 checkpoint is missing: {checkpoint}")
    random.Random(seed).shuffle(train)
    torch.manual_seed(seed)
    model = Transcriber(prompt=ANSWER_PROMPT)
    model.projector.load_state_dict(load_file(source))
    models.commit()
    optimizer = torch.optim.AdamW(model.projector.parameters(), lr=learning_rate)
    output = RUNS / uuid.uuid4().hex[:12]
    output.mkdir()
    print(f"[stage2] run={output.name} gpu={torch.cuda.get_device_name()} data={dataset.name} "
          f"train={len(train)} dev={len(dev)} batch_size={batch_size} stage1={checkpoint}", flush=True)

    milestones = [count for count in (5000, 15000) if count < len(train)] + [len(train)]
    step = clips = tokens = 0
    loss_sum = torch.zeros((), dtype=torch.float64, device="cuda")
    best = None
    started = perf_counter()
    for milestone in milestones:
        for batch in batches(train[clips:milestone], batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss, count = model.loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.projector.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            clips += len(batch)
            tokens += count
            loss_sum.add_(loss.detach() * count)
            if step == 1 or step % 25 == 0 or clips == milestone or step == max_steps:
                print(f"[train] step={step} clips={clips}/{len(train)} target_tokens={tokens} "
                      f"batch_loss={loss.item():.4f} train_loss_avg={loss_sum.item() / tokens:.4f} "
                      f"elapsed_s={perf_counter() - started:.1f} "
                      f"peak_reserved_gib={torch.cuda.max_memory_reserved() / 1024**3:.2f}", flush=True)
            if step == max_steps:
                break
        name = f"clips-{clips}"
        path = output / f"{name}.safetensors"
        save_file(
            {key: value.detach().cpu() for key, value in model.projector.state_dict().items()}, path,
            metadata={"encoder": ENCODER, "decoder": DECODER, "prompt": ANSWER_PROMPT,
                      "stage1_checkpoint": checkpoint, "dataset": dataset.name},
        )
        stage2_runs.commit()
        print(f"[checkpoint] path={path.relative_to(RUNS)} step={step}", flush=True)
        metrics = validate(model, dev, dev_rows, batch_size, preview_examples, output / f"{name}-predictions.jsonl")
        metrics.update(clips=clips, steps=step, checkpoint=path.relative_to(RUNS).as_posix())
        (output / f"{name}-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        stage2_runs.commit()
        print("[dev] " + json.dumps(metrics), flush=True)
        if best is None or metrics["dev_loss"] < best["dev_loss"]:
            best = metrics
        if step == max_steps:
            break
    return best


@app.local_entrypoint()
def prepare(train_examples: int = 30_000, dev_examples: int = 500, seed: int = 42):
    if min(train_examples, dev_examples) < 1:
        raise ValueError("Use positive train and dev example counts.")
    print(prepare_data.remote(train_examples, dev_examples, seed))


@app.local_entrypoint()
def train(
    checkpoint: str = STAGE1_CHECKPOINT, train_examples: int = 30_000, dev_examples: int = 500,
    seed: int = 42, batch_size: int = DEFAULT_BATCH_SIZE, learning_rate: float = 1e-4,
    max_steps: int = 0, dev_limit: int = 0, preview_examples: int = 24,
):
    if not re.fullmatch(r"[0-9a-f]{12}/epoch-[1-9][0-9]*\.safetensors", checkpoint):
        raise ValueError("Pass a relative Stage 1 checkpoint path such as RUN_ID/epoch-1.safetensors.")
    if min(train_examples, dev_examples, batch_size) < 1 or min(max_steps, dev_limit, preview_examples) < 0:
        raise ValueError("Use positive split sizes and batch size, and nonnegative step, dev, and preview limits.")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Use a finite positive learning rate.")
    print(run.remote(checkpoint, train_examples, dev_examples, seed, batch_size, learning_rate,
                     max_steps, dev_limit, preview_examples))
