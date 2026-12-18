"""Train the Stage 1 audio projector to answer spoken questions on Modal."""

from collections import Counter
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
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
LOCAL_BENCHMARKS = ROOT / "data/eval_sets"
REMOTE_BENCHMARKS = Path("/eval_sets")
source_files = ("prepare_stage2_train.py", "prepare_stage2_eval.py")
preparation_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1")
    .pip_install("pyarrow==19.0.1", "huggingface-hub==0.36.2", "tokenizers==0.21.4", "scipy", "soundfile")
    .env({"HF_HUB_DOWNLOAD_TIMEOUT": "60"})
    .add_local_python_source("train")
)
gpu_image = training_image.env({"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}).add_local_python_source("train", "eval")
for filename in source_files:
    preparation_image = preparation_image.add_local_file(ROOT / "data" / filename, f"/root/data/{filename}")
    gpu_image = gpu_image.add_local_file(ROOT / "data" / filename, f"/root/data/{filename}")
if LOCAL_BENCHMARKS.is_dir():
    gpu_image = gpu_image.add_local_dir(LOCAL_BENCHMARKS, str(REMOTE_BENCHMARKS))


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


def evaluate_best(model, best, batch_size, output):
    from safetensors.torch import load_file

    from eval.benchmark_inference import ANSWER_LIMITS, BBA_SUFFIX, BENCHMARKS, SYSTEM_PROMPTS, evaluate_benchmark

    source = RUNS / best["checkpoint"]
    model.projector.load_state_dict(load_file(source))
    model.projector.eval()
    torch = model.torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    directory = output / "benchmarks"
    directory.mkdir()
    config = {
        "checkpoint": best["checkpoint"], "projector_sha256": sha256(source.read_bytes()).hexdigest(),
        "dev_loss": best["dev_loss"], "decoder": DECODER, "encoder": ENCODER,
        "decoder_revision": model.decoder.config._commit_hash, "gpu": torch.cuda.get_device_name(),
        "batch_size": batch_size, "speech_input": "projected_audio_embeddings", "think": False, "do_sample": False,
        "system_prompts": SYSTEM_PROMPTS, "answer_max_new_tokens": ANSWER_LIMITS, "big_bench_audio_suffix": BBA_SUFFIX.strip(),
        "manifest_sha256": {
            name: sha256((REMOTE_BENCHMARKS / f"{name}.jsonl").read_bytes()).hexdigest() for name in BENCHMARKS
        },
    }
    (directory / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    predictions = {}
    for name in BENCHMARKS:
        rows = evaluate_benchmark(model, name, batch_size, sets=REMOTE_BENCHMARKS, include_text=False)
        write_predictions(directory, name, rows)
        stage2_runs.commit()
        predictions[name] = rows
    return {"config": config, "predictions": predictions}


def write_predictions(directory, name, rows):
    with (directory / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def log_benchmark(name, scorer, score):
    print(f"[benchmark] benchmark={name} judge={scorer} correct={score['correct']} "
          f"total={score['total']} accuracy={score['accuracy']:.1%}", flush=True)


@app.function(
    image=gpu_image, gpu=GPU, timeout=24 * 3600, cpu=4, memory=32768,
    volumes={str(DATA): data_volume, "/models": models, str(STAGE1): stage1_runs, str(RUNS): stage2_runs},
)
def run(checkpoint, train_examples, dev_examples, seed, batch_size, learning_rate, max_steps, dev_limit, preview_examples,
        benchmark_eval):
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
    if benchmark_eval:
        best["benchmarks"] = evaluate_best(model, best, batch_size, output)
    return best


@app.local_entrypoint()
def prepare(train_examples: int = 30_000, dev_examples: int = 500, seed: int = 42):
    if min(train_examples, dev_examples) < 1:
        raise ValueError("Use positive train and dev example counts.")
    print(prepare_data.remote(train_examples, dev_examples, seed))


def train_and_score(train_args, benchmark_eval, judge_big_bench):
    if not benchmark_eval:
        print(run.remote(*train_args, False))
        return

    import nltk

    from eval.benchmark_inference import BENCHMARKS, read_examples
    from eval.score_baselines import fetch_scorer, load_scorer, score_run

    for name in BENCHMARKS:
        for item in read_examples(LOCAL_BENCHMARKS, name):
            clip = LOCAL_BENCHMARKS / item["audio_path"]
            if not clip.is_file():
                raise FileNotFoundError(f"Missing benchmark clip {clip}. Run python data/prepare_stage2_eval.py first.")
    modality = ("speech",)
    api_key = None
    if judge_big_bench:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            print("[eval] No OpenAI key configured. Big Bench Audio will use answer matching.", flush=True)
    if api_key:
        from openai import OpenAI, OpenAIError
        from eval.judge_big_bench import DEFAULT_MODEL, regrade

        judge_model = os.getenv("OPENAI_JUDGE_MODEL", "").strip() or DEFAULT_MODEL

    with TemporaryDirectory() as temp:
        scorer_source = Path(temp)
        fetch_scorer(scorer_source)
        load_scorer(scorer_source)
        nltk.data.find("tokenizers/punkt_tab/english/")
        best = run.remote(*train_args, True)
        benchmarks = best.pop("benchmarks")
        output = ROOT / "eval/results" / f"stage2-{Path(best['checkpoint']).parent.name}"
        output.mkdir(parents=True)
        (output / "run_config.json").write_text(json.dumps(benchmarks["config"], indent=2) + "\n", encoding="utf-8")
        for name, rows in benchmarks["predictions"].items():
            write_predictions(output, name, rows)
        summary = score_run(output, scorer_source, modality)
    print(json.dumps({"best": best, "output": str(output), "scores": summary}, indent=2), flush=True)
    for name, score in summary.items():
        log_benchmark(name, score["metric"], score["speech"])
    if api_key:
        try:
            with OpenAI(api_key=api_key, timeout=45.0, max_retries=2) as client:
                regrade(client, judge_model, output, modality)
            judged = json.loads((output / "big_bench_audio_openai_judgments.json").read_text(encoding="utf-8"))
            log_benchmark("big_bench_audio", judge_model, judged["scores"]["speech"])
        except OpenAIError as error:
            status = getattr(error, "status_code", type(error).__name__)
            raise RuntimeError(f"OpenAI judging stopped ({status}). Resume with "
                               f"python -m eval.judge_big_bench --speech-only {output}") from None


@app.local_entrypoint()
def train(
    checkpoint: str = STAGE1_CHECKPOINT, train_examples: int = 30_000, dev_examples: int = 500,
    seed: int = 42, batch_size: int = DEFAULT_BATCH_SIZE, learning_rate: float = 1e-4,
    max_steps: int = 0, dev_limit: int = 0, preview_examples: int = 24,
    benchmark_eval: bool = True, judge_big_bench: bool = True,
):
    if not re.fullmatch(r"[0-9a-f]{12}/epoch-[1-9][0-9]*\.safetensors", checkpoint):
        raise ValueError("Pass a relative Stage 1 checkpoint path such as RUN_ID/epoch-1.safetensors.")
    if min(train_examples, dev_examples, batch_size) < 1 or min(max_steps, dev_limit, preview_examples) < 0:
        raise ValueError("Use positive split sizes and batch size, and nonnegative step, dev, and preview limits.")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Use a finite positive learning rate.")
    train_and_score((checkpoint, train_examples, dev_examples, seed, batch_size, learning_rate,
                     max_steps, dev_limit, preview_examples), benchmark_eval, judge_big_bench)
