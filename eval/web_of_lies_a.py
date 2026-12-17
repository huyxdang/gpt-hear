"""Run the three Web of Lies suffix interventions on the original batches."""
import json
from hashlib import sha256
from pathlib import Path
import random

from eval import run_baselines as base
from eval.benchmark_inference import AUDIO_SLOT, batches

app = base.app
BENCH = "big_bench_audio"
SUFFIXES = {
    "A1": base.BBA_SUFFIX,
    "A2": "",
    "A3": "\n\nAnswer only Yes or No.",
    "A4": "\n\nThink through each statement before answering Yes or No.",
}
CHECKPOINT = "ced277dcb34f/clips-30000.safetensors"


@app.function(image=base.image, gpu="H100!", volumes=base.VOLUMES, timeout=900, max_containers=1)
def compare(config):
    import numpy as np
    import torch
    from huggingface_hub import try_to_load_from_cache
    from safetensors.torch import load_file
    from train.stage1 import DECODER, ENCODER

    random.seed(base.SEED)
    np.random.seed(base.SEED)
    torch.manual_seed(base.SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    assert config["seed"] == base.SEED and config["stage2_projector"] == CHECKPOINT
    source = Path("/stage2") / CHECKPOINT
    assert sha256(source.read_bytes()).hexdigest() == config["stage2_projector_sha256"]
    assert Path(try_to_load_from_cache(DECODER, "config.json")).parent.name == config["decoder_revision"]
    archive = try_to_load_from_cache(ENCODER, ENCODER.split("/")[-1] + ".nemo")
    assert Path(archive).parent.name == config["encoder_revision"]
    sets = base.REMOTE_EXPANDED
    assert sha256((sets / f"{BENCH}.jsonl").read_bytes()).hexdigest() == config["manifest_sha256"][BENCH]
    rows = base.read_examples(sets, BENCH, base.EXPANDED_BENCHMARKS)
    rows.sort(key=lambda r: (r["duration_seconds"], r["id"]))
    model = base.Transcriber()
    model.tokenizer.padding_side = "left"
    model.projector.load_state_dict(load_file(source))
    results = []
    with torch.inference_mode():
        for batch in batches(rows, config["batch_size"]):
            web = [i for i, r in enumerate(batch) if r["category"] == "web_of_lies"]
            if not web:
                continue
            # Preserve the original audio padding, then reuse the exact frames for every suffix.
            frames = model.audio_frames([(sets / r["audio_path"], "") for r in batch])
            subset = [dict(batch[i]) for i in web]
            for key in ("A2", "A3", "A4"):
                messages = [{"role": "system", "content": config["system_prompts"][BENCH]},
                            {"role": "user", "content": AUDIO_SLOT + SUFFIXES[key]}]
                prefixes = [model.audio_chat_prefix(messages, [frames[i]]) for i in web]
                answers = model.generate_from_prefixes(prefixes, max_new_tokens=config["answer_max_new_tokens"][BENCH])
                for item, answer in zip(subset, answers, strict=True):
                    item[key] = answer.strip()
            results.extend(subset)
            print("Web of Lies", len(results), "/ 50", flush=True)
    return results


@app.local_entrypoint()
def run_a():
    saved = base.ROOT / "eval/results/expanded-ced277dcb34f"
    out = saved.parent / "web-of-lies-A-ced277dcb34f"
    config = json.loads((saved / "run_config.json").read_text())
    assert config["big_bench_audio_suffix"] == SUFFIXES["A1"].strip()
    baseline = {r["id"]:r for r in map(json.loads,(saved / f"{BENCH}.jsonl").read_text().splitlines()) if r["category"] == "web_of_lies"}
    assert len(baseline) == 50
    out.mkdir()
    (out / "config.json").write_text(json.dumps(dict(parent=config, suffixes=SUFFIXES), indent=2))
    rows = compare.remote(config)
    assert len(rows) == 50 and {r["id"] for r in rows} == baseline.keys()
    for r in rows:
        old = baseline[r["id"]]
        assert all(r[k] == old[k] for k in ["prompt","audio_path","official_answer"])
        r["A1"] = old["stage2_answer"]
    (out / "answers.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
