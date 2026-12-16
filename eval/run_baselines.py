"""Compare Stage 1 speech input and Qwen3-4B text input on matched prompts."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import modal

from train.stage1 import Transcriber, batches, training_image


ROOT = Path(__file__).resolve().parents[1]
SETS = Path("/eval_sets")
BENCHMARKS = {"big_bench_audio": 40, "voicebench_ifeval": 100}
STAGE1_CHECKPOINT = "1125ba8ef374/epoch-1.safetensors"
STAGE1_SHA256 = "063c89b5a8d58265c767daf5aa14cc77fe2a0876caafbfef3e3de7f65ecbace1"
DECODER_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
ENCODER_REVISION = "e60371c84e0d84d12d3ce5c94732022c8388b7ea"
SEED = 42
ASR_LIMIT = 768
SYSTEM_PROMPTS = {
    "voicebench_ifeval": "You are a helpful assistant. Follow the user's instructions, including their formatting and length requirements.",
    "big_bench_audio": "Answer the user's question. Return only the final answer using the options when provided.",
}
ANSWER_LIMITS = {"voicebench_ifeval": 1024, "big_bench_audio": 768}
BBA_SUFFIX = "\n\nGive only the final answer as a single choice or number."

app = modal.App("gpt-hear-eval-baselines")
image = (
    training_image.env({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": str(SEED), "HF_HUB_OFFLINE": "1"})
    .add_local_python_source("train")
    .add_local_dir(ROOT / "data/eval_sets", str(SETS))
)


def read_examples(root, benchmark):
    with (root / f"{benchmark}.jsonl").open(encoding="utf-8") as handle:
        examples = [json.loads(line) for line in handle]
    if len(examples) != BENCHMARKS[benchmark] or len({item["id"] for item in examples}) != len(examples):
        raise ValueError(f"Unexpected count or duplicate IDs in {benchmark}.")
    return examples


def answer_batch(model, benchmark, questions):
    if benchmark == "big_bench_audio":
        questions = [question + BBA_SUFFIX for question in questions]
    prompts = [
        model.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPTS[benchmark]}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for question in questions
    ]
    inputs = model.tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
    inputs = inputs.to(model.decoder.device)
    ids = model.decoder.generate(
        **inputs, max_new_tokens=ANSWER_LIMITS[benchmark], do_sample=False,
        temperature=None, top_p=None, top_k=None, eos_token_id=model.eos, pad_token_id=model.pad,
    )
    completions = ids[:, inputs.input_ids.size(1):]
    return [answer.strip() for answer in model.tokenizer.batch_decode(completions, skip_special_tokens=True)]


def evaluate_benchmark(model, benchmark, batch_size):
    examples = read_examples(SETS, benchmark)
    ordered = sorted(examples, key=lambda item: (item["duration_seconds"], item["id"]))
    output = {}
    started = perf_counter()
    with model.torch.inference_mode():
        for batch in batches(ordered, batch_size):
            # The prepared WAVs already match the Stage 1 encoder input format.
            transcripts = model.transcribe([(SETS / item["audio_path"], "") for item in batch], max_new_tokens=ASR_LIMIT)
            transcripts = [transcript.strip() for transcript in transcripts]
            text_answers = answer_batch(model, benchmark, [item["prompt"] for item in batch])
            nonempty = [index for index, transcript in enumerate(transcripts) if transcript]
            speech_answers = [""] * len(batch)
            if nonempty:
                answers = answer_batch(model, benchmark, [transcripts[index] for index in nonempty])
                for index, answer in zip(nonempty, answers, strict=True):
                    speech_answers[index] = answer
            for item, transcript, speech_answer, text_answer in zip(batch, transcripts, speech_answers, text_answers, strict=True):
                output[item["id"]] = {
                    **item, "speech_transcript": transcript, "speech_answer": speech_answer,
                    "text_answer": text_answer,
                }
            print(f"[eval] {benchmark} pairs={len(output)}/{len(examples)} elapsed_s={perf_counter() - started:.1f}", flush=True)
    return [output[item["id"]] for item in examples]


@app.function(
    image=image, gpu="H100!", max_containers=1, cpu=4, memory=16384, timeout=3600,
    volumes={
        "/models": modal.Volume.from_name("gpt-hear-model-cache"),
        "/stage1": modal.Volume.from_name("gpt-hear-stage1-runs"),
    },
)
def evaluate(benchmarks, batch_size):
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
    model.projector.load_state_dict(load_file(source))
    model.tokenizer.padding_side = "left"
    yield "run_config", {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "decoder": DECODER, "decoder_revision": decoder_config.parent.name,
        "encoder": ENCODER, "encoder_revision": encoder_archive.parent.name,
        "projector": STAGE1_CHECKPOINT, "projector_sha256": projector_sha,
        "batch_size": batch_size, "seed": SEED, "asr_max_new_tokens": ASR_LIMIT,
        "answer_max_new_tokens": {name: ANSWER_LIMITS[name] for name in benchmarks},
        "system_prompts": {name: SYSTEM_PROMPTS[name] for name in benchmarks},
        "benchmarks": {name: BENCHMARKS[name] for name in benchmarks}, "think": False, "do_sample": False,
        "big_bench_audio_suffix": BBA_SUFFIX.strip() if "big_bench_audio" in benchmarks else None,
        "manifest_sha256": {
            name: sha256((SETS / f"{name}.jsonl").read_bytes()).hexdigest() for name in benchmarks
        },
    }
    for benchmark in benchmarks:
        yield benchmark, evaluate_benchmark(model, benchmark, batch_size)


@app.local_entrypoint()
def main(batch_size: int = 24, output_dir: str = "", benchmark: str = ""):
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if benchmark and benchmark not in BENCHMARKS:
        raise ValueError(f"Choose a benchmark from {', '.join(BENCHMARKS)}.")
    benchmarks = [benchmark] if benchmark else list(BENCHMARKS)
    for name in benchmarks:
        read_examples(ROOT / "data/eval_sets", name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(output_dir) if output_dir else ROOT / "eval/results" / stamp
    output.mkdir(parents=True, exist_ok=bool(benchmark))
    config_name = f"run_config-{benchmark}.json" if benchmark else "run_config.json"
    if any((output / filename).exists() for filename in [config_name, *(f"{name}.jsonl" for name in benchmarks)]):
        raise FileExistsError(f"Evaluation output already exists in {output}.")
    print(f"Writing paired responses to {output.resolve()}", flush=True)
    for name, rows in evaluate.remote_gen(benchmarks, batch_size):
        if name == "run_config":
            (output / config_name).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
            continue
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for item in rows:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[saved] {name} pairs={len(rows)}", flush=True)
