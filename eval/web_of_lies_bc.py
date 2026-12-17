"""Web of Lies transcription probes and matched text vs audio controls."""
import json
from hashlib import sha256
from pathlib import Path
import random

from eval import run_baselines as base
from eval.benchmark_inference import AUDIO_SLOT, batches

app = base.app
BENCH = "big_bench_audio"
SUFFIXES = {"original": base.BBA_SUFFIX, "binary": "\n\nAnswer only Yes or No."}
CHECKPOINT = "ced277dcb34f/clips-30000.safetensors"


@app.function(image=base.image, gpu="H100!", volumes=base.VOLUMES, timeout=900, retries=0, max_containers=1)
def probe(config):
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
    stage1 = Path("/stage1") / config["projector"]
    assert sha256(stage1.read_bytes()).hexdigest() == config["projector_sha256"]
    results = [dict(r) for r in rows if r["category"]=="web_of_lies"]
    by_id = {r["id"]: r for r in results}
    with torch.inference_mode():
        for stage, path in [("s1", stage1), ("s2", source)]:
            model.projector.load_state_dict(load_file(path))
            for batch in batches(rows, config["batch_size"]):
                web = [i for i,r in enumerate(batch) if r["id"] in by_id]
                if not web:
                    continue
                frames = model.audio_frames([(sets / r["audio_path"], "") for r in batch])
                prefixes = [torch.cat((model.before, frames[i], model.after)) for i in web]
                transcripts = model.generate_from_prefixes(prefixes, max_new_tokens=192)
                for i, text in zip(web, transcripts, strict=True):
                    by_id[batch[i]["id"]][stage] = text.strip()
            print("Transcribed", stage, len(results), flush=True)
        for mode, suffix in SUFFIXES.items():
            for field in ("prompt", "s1", "s2"):
                if field == "prompt" and mode == "original":
                    continue  # Already saved.
                key = mode + "_" + field
                for batch in batches(results, config["batch_size"]):
                    prompts = [model.tokenizer.apply_chat_template(
                        [{"role":"system", "content":config["system_prompts"][BENCH]},
                         {"role":"user","content":r[field] + suffix}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False
                    ) for r in batch]
                    inputs = model.tokenizer(prompts, add_special_tokens=False, padding=True,
                                             return_tensors="pt").to(model.decoder.device)
                    ids = model.decoder.generate(**inputs, max_new_tokens=config["answer_max_new_tokens"][BENCH],
                        do_sample=False, temperature=None, top_p=None, top_k=None,
                        eos_token_id=model.eos, pad_token_id=model.pad)
                    answers = model.tokenizer.batch_decode(ids[:,inputs.input_ids.size(1):], skip_special_tokens=True)
                    for r, answer in zip(batch, answers, strict=True):
                        r[key] = answer.strip()
                print("Answered", key, len(results), flush=True)
    return results


@app.local_entrypoint()
def run_bc():
    from train.stage1 import PROMPT
    saved = base.ROOT / "eval/results/expanded-ced277dcb34f"
    out = saved.parent / "web-of-lies-BC-ced277dcb34f"
    config = json.loads((saved / "run_config.json").read_text())
    prev = saved.parent / "web-of-lies-A-ced277dcb34f"
    assert json.loads((prev/"config.json").read_text())["suffixes"]["A3"] == SUFFIXES["binary"]
    a = {r["id"]: r for r in map(json.loads,(prev/"answers.jsonl").read_text().splitlines())}
    baseline = {r["id"]: r for r in map(json.loads,(saved / f"{BENCH}.jsonl").read_text().splitlines()) if r["category"] == "web_of_lies"}
    assert len(a)==50 and a.keys()==baseline.keys()
    out.mkdir()
    (out/"config.json").write_text(json.dumps(dict(parent=config,suffixes=SUFFIXES,transcription_prompt=PROMPT,transcription_limit=192),indent=2))
    rows=probe.remote(config)
    assert len(rows)==50 and {r["id"] for r in rows}==a.keys()
    for r in rows:
        old=baseline[r["id"]]
        prior=a[r["id"]]
        assert all(r[k]==old[k]==prior[k] for k in ["prompt","audio_path","official_answer"])
        r.update(original_prompt=old["text_answer"],original_audio=old["stage2_answer"],binary_audio=prior["A3"])
    (out/"answers.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
