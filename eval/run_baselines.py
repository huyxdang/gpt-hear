"""Compare Qwen3-4B text input and direct speech checkpoints on matched prompts."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from uuid import uuid4

import modal

from eval.benchmark_inference import (
    ANSWER_LIMITS, BBA_SUFFIX, BENCHMARKS, EXPANDED_BENCHMARKS, SETS, SYSTEM_PROMPTS, evaluate_benchmark, read_examples,
)
from train.stage1 import Transcriber, training_image


ROOT = Path(__file__).resolve().parents[1]
LOCAL_EXPANDED = ROOT / "data/eval_sets_expanded"
REMOTE_EXPANDED = Path("/eval_sets_expanded")
STAGE1_CHECKPOINT = "1125ba8ef374/epoch-1.safetensors"
STAGE1_SHA256 = "063c89b5a8d58265c767daf5aa14cc77fe2a0876caafbfef3e3de7f65ecbace1"
DECODER_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
ENCODER_REVISION = "e60371c84e0d84d12d3ce5c94732022c8388b7ea"
SEED = 42
app = modal.App("gpt-hear-eval-baselines")
STAGE2_VOLUME_NAME = "gpt-hear-stage2-runs"
stage2_volume = modal.Volume.from_name(STAGE2_VOLUME_NAME)
VOLUMES = {
    "/models": modal.Volume.from_name("gpt-hear-model-cache"),
    "/stage1": modal.Volume.from_name("gpt-hear-stage1-runs"),
    "/stage2": stage2_volume,
}
image = (
    training_image.env({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": str(SEED), "HF_HUB_OFFLINE": "1"})
    .add_local_python_source("train", "eval")
    .add_local_dir(ROOT / "data/eval_sets", str(SETS))
)
if LOCAL_EXPANDED.is_dir():
    image = image.add_local_dir(LOCAL_EXPANDED, str(REMOTE_EXPANDED))


def generate_results(benchmarks, batch_size, expanded, stage2_checkpoint, stage2_only=False):
    import numpy as np
    import torch
    from huggingface_hub import try_to_load_from_cache
    from safetensors.torch import load_file

    from train.stage1 import DECODER, ENCODER

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    source = Path("/stage1") / STAGE1_CHECKPOINT
    projector_sha = sha256(source.read_bytes()).hexdigest()
    decoder_config = Path(try_to_load_from_cache(DECODER, "config.json"))
    encoder_archive = Path(try_to_load_from_cache(ENCODER, f"{ENCODER.split('/')[-1]}.nemo"))
    if (decoder_config.parent.name, encoder_archive.parent.name, projector_sha) != (
        DECODER_REVISION, ENCODER_REVISION, STAGE1_SHA256,
    ):
        raise ValueError("The cached model revisions or Stage 1 projector differ from the baseline config.")
    model = Transcriber()
    model.tokenizer.padding_side = "left"
    stage1_weights = load_file(source)
    sets, counts = (REMOTE_EXPANDED, EXPANDED_BENCHMARKS) if expanded else (SETS, BENCHMARKS)
    stage2_metadata = {}
    if stage2_checkpoint:
        stage2_source = Path("/stage2") / stage2_checkpoint
        stage2_weights = load_file(stage2_source)
        stage2_metadata = {"stage2_projector": stage2_checkpoint,
                           "stage2_projector_sha256": sha256(stage2_source.read_bytes()).hexdigest()}
    yield "run_config", {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "decoder": DECODER, "decoder_revision": decoder_config.parent.name,
        "encoder": ENCODER, "encoder_revision": encoder_archive.parent.name,
        "projector": STAGE1_CHECKPOINT, "projector_sha256": projector_sha,
        "batch_size": batch_size, "seed": SEED, "speech_input": "projected_audio_embeddings",
        "answer_max_new_tokens": {name: ANSWER_LIMITS[name] for name in benchmarks},
        "system_prompts": {name: SYSTEM_PROMPTS[name] for name in benchmarks},
        "benchmarks": {name: counts[name] for name in benchmarks}, "think": False, "do_sample": False,
        "big_bench_audio_suffix": BBA_SUFFIX.strip() if "big_bench_audio" in benchmarks else None,
        "manifest_sha256": {
            name: sha256((sets / f"{name}.jsonl").read_bytes()).hexdigest() for name in benchmarks
        },
        **stage2_metadata,
    }
    for benchmark in benchmarks:
        if stage2_only:
            model.projector.load_state_dict(stage2_weights)
            print(f"[condition] {benchmark} stage2", flush=True)
            yield benchmark, evaluate_benchmark(model, benchmark, batch_size, sets=sets, counts=counts, include_text=False)
            continue
        model.projector.load_state_dict(stage1_weights)
        print(f"[condition] {benchmark} stage1 and text", flush=True)
        rows = evaluate_benchmark(model, benchmark, batch_size, sets=sets, counts=counts)
        if stage2_checkpoint:
            model.projector.load_state_dict(stage2_weights)
            print(f"[condition] {benchmark} stage2", flush=True)
            stage2_rows = evaluate_benchmark(model, benchmark, batch_size, sets=sets, counts=counts, include_text=False)
            for row, stage2_row in zip(rows, stage2_rows, strict=True):
                row["stage2_answer"] = stage2_row["speech_answer"]
        yield benchmark, rows


@app.function(image=image, gpu="H100!", max_containers=1, cpu=4, memory=16384, timeout=7200, volumes=VOLUMES)
def evaluate(benchmarks, batch_size, expanded, stage2_checkpoint):
    yield from generate_results(benchmarks, batch_size, expanded, stage2_checkpoint)


def save_result(output, name, rows, config_name="run_config.json"):
    if name == "run_config":
        (output / config_name).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        return
    with (output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[saved] {name} pairs={len(rows)}", flush=True)


@app.function(image=image, gpu="H100!", max_containers=2, cpu=4, memory=16384, timeout=7200, volumes=VOLUMES)
def evaluate_to_volume(benchmark, batch_size, expanded, stage2_checkpoint, output_path):
    output = Path("/stage2") / output_path
    output.mkdir()
    for name, rows in generate_results([benchmark], batch_size, expanded, stage2_checkpoint, bool(stage2_checkpoint)):
        save_result(output, name, rows)
    stage2_volume.commit()
    print(f"[committed] {output_path}", flush=True)


@app.local_entrypoint()
def main(batch_size: int = 24, output_dir: str = "", benchmark: str = "", expanded: bool = False,
         stage2_checkpoint: str = "", durable: bool = False):
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if stage2_checkpoint and not re.fullmatch(r"[0-9a-f]{12}/clips-[1-9][0-9]*\.safetensors", stage2_checkpoint):
        raise ValueError("Pass a relative Stage 2 checkpoint path such as RUN_ID/clips-30000.safetensors.")
    sets, counts = (LOCAL_EXPANDED, EXPANDED_BENCHMARKS) if expanded else (ROOT / "data/eval_sets", BENCHMARKS)
    if benchmark and benchmark not in counts:
        raise ValueError(f"Choose a benchmark from {', '.join(counts)}.")
    benchmarks = [benchmark] if benchmark else list(counts)
    for name in benchmarks:
        read_examples(sets, name, counts)
    if durable:
        if not benchmark or not stage2_checkpoint or output_dir:
            raise ValueError("For detached storage, specify one benchmark and a Stage 2 checkpoint. Omit --output-dir.")
        run_id = uuid4().hex[:12]
        parent = Path(stage2_checkpoint).parent
        for condition, checkpoint in (("stage1-text", ""), ("stage2", stage2_checkpoint)):
            path = parent / f"{benchmark}-{run_id}-{condition}"
            call = evaluate_to_volume.spawn(benchmark, batch_size, expanded, checkpoint, str(path))
            print(f"[submitted] {condition} call={call.object_id} volume={STAGE2_VOLUME_NAME} path={path}", flush=True)
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(output_dir) if output_dir else ROOT / "eval/results" / stamp
    output.mkdir(parents=True, exist_ok=bool(benchmark))
    config_name = f"run_config-{benchmark}.json" if benchmark else "run_config.json"
    if any((output / filename).exists() for filename in [config_name, *(f"{name}.jsonl" for name in benchmarks)]):
        raise FileExistsError(f"Evaluation output already exists in {output}.")
    print(f"Writing paired responses to {output.resolve()}", flush=True)
    for name, rows in evaluate.remote_gen(benchmarks, batch_size, expanded, stage2_checkpoint):
        save_result(output, name, rows, config_name)
