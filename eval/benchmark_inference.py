"""Shared generation for the paired speech benchmarks."""

import json
from pathlib import Path
from time import perf_counter

from train.stage1 import AUDIO_SLOT, batches

SETS = Path("/eval_sets")
BENCHMARKS = {"big_bench_audio": 40, "voicebench_ifeval": 100}
EXPANDED_BENCHMARKS = {"big_bench_audio": 200, "voicebench_ifeval": 345}
SYSTEM_PROMPTS = {
    "voicebench_ifeval": "You are a helpful assistant. Follow the user's instructions, including their formatting and length requirements.",
    "big_bench_audio": "Answer the user's question. Return only the final answer using the options when provided.",
}
ANSWER_LIMITS = {"voicebench_ifeval": 1024, "big_bench_audio": 768}
BBA_SUFFIX = "\n\nGive only the final answer as a single choice or number."


def read_examples(root, benchmark, counts=BENCHMARKS):
    with (root / f"{benchmark}.jsonl").open(encoding="utf-8") as handle:
        examples = [json.loads(line) for line in handle]
    if len(examples) != counts[benchmark] or len({item["id"] for item in examples}) != len(examples):
        raise ValueError(f"Unexpected count or duplicate IDs in {benchmark}.")
    return examples


def answer_messages(benchmark, question):
    if benchmark == "big_bench_audio":
        question += BBA_SUFFIX
    return [{"role": "system", "content": SYSTEM_PROMPTS[benchmark]}, {"role": "user", "content": question}]


def answer_batch(model, benchmark, questions):
    prompts = [
        model.tokenizer.apply_chat_template(
            answer_messages(benchmark, question),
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


def evaluate_benchmark(model, benchmark, batch_size, *, sets=SETS, include_text=True, counts=BENCHMARKS):
    examples = read_examples(sets, benchmark, counts)
    ordered = sorted(examples, key=lambda item: (item["duration_seconds"], item["id"]))
    output = {}
    started = perf_counter()
    with model.torch.inference_mode():
        for batch in batches(ordered, batch_size):
            speech_messages = answer_messages(benchmark, AUDIO_SLOT)
            frames = model.audio_frames([(sets / item["audio_path"], "") for item in batch])
            prefixes = [model.audio_chat_prefix(speech_messages, [clip]) for clip in frames]
            speech_answers = model.generate_from_prefixes(prefixes, max_new_tokens=ANSWER_LIMITS[benchmark])
            for item, answer in zip(batch, speech_answers, strict=True):
                output[item["id"]] = {**item, "speech_answer": answer.strip()}
            if include_text:
                text_answers = answer_batch(model, benchmark, [item["prompt"] for item in batch])
                for item, answer in zip(batch, text_answers, strict=True):
                    output[item["id"]]["text_answer"] = answer
            print(f"[eval] {benchmark} examples={len(output)}/{len(examples)} elapsed_s={perf_counter() - started:.1f}", flush=True)
    return [output[item["id"]] for item in examples]
