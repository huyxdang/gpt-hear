"""Stream and materialize the Stage 2 spoken-instruction training splits."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from math import gcd
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import unicodedata
from urllib.request import urlopen


REPO = "gpt-omni/VoiceAssistant-400K"
REVISION = "65dab707fcdd3d43dcfb834398aa9fed4116be3a"
SHARDS = 325
SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 20
MAX_TARGET_TOKENS = 192
END = "<|im_end|>"
PREP_VERSION = 1


def dataset_name(train_examples, dev_examples, seed):
    return f"voiceassistant-v{PREP_VERSION}-train{train_examples}-dev{dev_examples}-seed{seed}"


def normalize_prompt(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = " ".join(re.findall(r"\w+(?:'\w+)*", text))
    return text.removesuffix(" answer the question")


def evaluation_prompts(fs):
    import pyarrow.parquet as pq

    from data.prepare_stage2_eval import BBH_REVISION, VOICE_REPO, VOICE_REVISION

    path = f"datasets/{VOICE_REPO}@{VOICE_REVISION}/ifeval/test-00000-of-00001.parquet"
    with fs.open(path, "rb", block_size=1 << 20) as source:
        voice = pq.ParquetFile(source).read(columns=["prompt"])["prompt"].to_pylist()
    prompts = {normalize_prompt(prompt) for prompt in voice}
    for category in ("formal_fallacies", "navigate", "object_counting", "web_of_lies"):
        url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/{BBH_REVISION}/bbh/{category}.json"
        with urlopen(url, timeout=30) as response:
            examples = json.load(response)["examples"]
        prompts.update(normalize_prompt(row["input"]) for row in examples)
    return prompts


def stream_rows(fs, seed, prefetch):
    import pyarrow.parquet as pq

    columns = ["split_name", "index", "round", "question", "answer", "question_audio"]
    rng = random.Random(seed)
    shards = list(range(SHARDS))
    rng.shuffle(shards)
    def open_shard(shard):
        path = f"datasets/{REPO}@{REVISION}/data/train-{shard:05d}-of-{SHARDS:05d}.parquet"
        return fs.open(path, "rb", block_size=1 << 20)

    if prefetch == 1:
        for shard in shards:
            with open_shard(shard) as source:
                for batch in pq.ParquetFile(source).iter_batches(batch_size=32, columns=columns):
                    yield from batch.to_pylist()
        return

    def read_shard(shard):
        with open_shard(shard) as source:
            return pq.ParquetFile(source).read(columns=columns)

    # Prefetch a few projected shards in parallel while consuming in seeded order.
    with ThreadPoolExecutor(max_workers=prefetch) as workers:
        pending = deque(workers.submit(read_shard, shard) for shard in shards[:prefetch])
        remaining = iter(shards[prefetch:])
        while pending:
            table = pending.popleft().result()
            shard = next(remaining, None)
            if shard is not None:
                pending.append(workers.submit(read_shard, shard))
            for batch in table.to_batches(max_chunksize=32):
                yield from batch.to_pylist()


def read_audio(audio):
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile

    if not audio or not audio["bytes"]:
        raise ValueError("Missing question audio")
    with soundfile.SoundFile(BytesIO(audio["bytes"])) as source:
        rate = source.samplerate
        if not rate or not 0.2 <= len(source) / rate <= MAX_AUDIO_SECONDS:
            raise ValueError("Question duration outside the supported range")
        pcm = source.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(pcm).all():
        raise ValueError("Invalid PCM samples")
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        pcm = resample_poly(pcm, SAMPLE_RATE // divisor, rate // divisor)
    return pcm


def prepare_rows(rows, output, counts, seed, blocked, tokenizer):
    import soundfile

    seed_prefix = f"{seed}:".encode()
    seen = set()
    kept = Counter()
    skipped = Counter()
    audio_dir = output / "audio"
    audio_dir.mkdir()
    total_audio_seconds = 0.0
    with (output / "train.jsonl").open("w", encoding="utf-8") as train, (output / "dev.jsonl").open("w", encoding="utf-8") as dev:
        files = {"train": train, "dev": dev}
        for row in rows:
            # This corpus uses round 0 for the first dialogue turn and "None" for standalone pairs.
            if row["split_name"] == "identity" or str(row["round"]).strip().lower() not in ("0", "none", ""):
                skipped["identity_or_follow_up"] += 1
                continue
            question = (row["question"] or "").strip()
            answer = (row["answer"] or "").strip()
            key = normalize_prompt(question)
            if not key or not answer or "<|" in answer:
                skipped["invalid_text"] += 1
                continue
            if key in blocked or key in seen:
                skipped["duplicate_or_held_out"] += 1
                continue
            key_bytes = sha256(seed_prefix + key.encode()).digest()
            partition = int.from_bytes(key_bytes[:8], "big") / 2**64
            split = "dev" if partition < counts["dev"] / sum(counts.values()) else "train"
            if kept[split] == counts[split]:
                continue
            token_count = len(tokenizer.encode(answer + END, add_special_tokens=False).ids)
            if token_count > MAX_TARGET_TOKENS:
                skipped["long_answer"] += 1
                continue
            try:
                pcm = read_audio(row["question_audio"])
            except (ValueError, soundfile.LibsndfileError):
                skipped["invalid_audio"] += 1
                continue
            clip_id = key_bytes.hex()[:24]
            path = audio_dir / f"{clip_id}.flac"
            soundfile.write(path, pcm, SAMPLE_RATE, subtype="PCM_16")
            seconds = len(pcm) / SAMPLE_RATE
            files[split].write(json.dumps({
                "id": clip_id, "source_index": row["index"], "source_split": row["split_name"],
                "question": question, "answer": answer, "audio_path": path.relative_to(output).as_posix(),
                "audio_seconds": seconds, "answer_tokens": token_count,
            }, ensure_ascii=False) + "\n")
            seen.add(key)
            kept[split] += 1
            total_audio_seconds += seconds
            total_kept = sum(kept.values())
            if total_kept % 1000 == 0:
                print(f"[prepare] train={kept['train']}/{counts['train']} dev={kept['dev']}/{counts['dev']}", flush=True)
            if total_kept == sum(counts.values()):
                break
    if dict(kept) != counts:
        raise RuntimeError(f"Source exhausted after keeping {dict(kept)} of {counts}")
    return {"counts": dict(kept), "skipped": dict(skipped), "audio_hours": total_audio_seconds / 3600}


def prepare(root, train_examples, dev_examples, seed, decoder):
    from huggingface_hub import HfFileSystem, hf_hub_download
    from tokenizers import Tokenizer

    counts = {"train": train_examples, "dev": dev_examples}
    root = Path(root)
    output = root / dataset_name(train_examples, dev_examples, seed)
    if (output / "summary.json").is_file():
        return json.loads((output / "summary.json").read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    print("[prepare] Loading held-out prompt exclusions and the answer tokenizer.", flush=True)
    blocked = evaluation_prompts(fs)
    tokenizer = Tokenizer.from_file(hf_hub_download(decoder, "tokenizer.json"))
    print(f"[prepare] Streaming {REPO} for {counts} with {len(blocked)} held-out prompts excluded.", flush=True)
    prefetch = 4 if sum(counts.values()) >= 1000 else 1
    with TemporaryDirectory(dir=root) as scratch, closing(stream_rows(fs, seed, prefetch)) as rows:
        staging = Path(scratch) / output.name
        staging.mkdir()
        summary = prepare_rows(rows, staging, counts, seed, blocked, tokenizer)
        summary.update(dataset=output.name, source=REPO, revision=REVISION, seed=seed, excluded_prompts=len(blocked))
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return summary
