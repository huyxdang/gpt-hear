#!/usr/bin/env python3
"""Build the paired, 16 kHz speech and text evaluation sets for Stage 2."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
import wave

import numpy as np
import pyarrow.parquet as pq


VOICE_REPO = "hlt-lab/voicebench"
VOICE_REVISION = "b02edcef1330480be3a11bd6f7434ac32f05ad08"
AUDIO_REPO = "ArtificialAnalysis/big_bench_audio"
AUDIO_REVISION = "af7bb9c25b015792583ca4da3ee27ec62cb79fe6"
BBH_REVISION = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
VOICE_SEED = 42

# Hugging Face speech-to-speech's `vibe` selection at b85210d6b77b629c5fd576fa651f206a663c.
# The upstream sampler uses seed 0 and alternates categories in this order.
VIBE_IDS = (
    233, 250, 692, 911, 214, 331, 687, 839, 97, 341, 725, 922, 236, 368, 661, 844,
    211, 398, 584, 848, 169, 285, 577, 895, 242, 324, 595, 764, 47, 284, 715, 866,
    101, 359, 509, 821, 152, 420, 514, 786,
)


def hub_url(repo, revision, path):
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def fetch(url, destination):
    if destination.is_file():
        return destination
    pending = destination.with_suffix(destination.suffix + ".part")
    with urlopen(url, timeout=45) as response, pending.open("wb") as file:
        shutil.copyfileobj(response, file)
    pending.replace(destination)
    return destination


def as_wav(recording, destination):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(destination)],
        input=recording, check=True,
    )
    with wave.open(str(destination)) as file:
        if (file.getnchannels(), file.getframerate(), file.getsampwidth()) != (1, 16000, 2) or not file.getnframes():
            raise ValueError(f"Invalid output WAV: {destination}")
        return round(file.getnframes() / file.getframerate(), 3)


def voice_sample(rows, count=100):
    instruction_types = sorted({kind for row in rows for kind in row["instruction_id_list"]})
    requirement_counts = sorted({len(row["instruction_id_list"]) for row in rows})
    lengths = np.array([len(row["prompt"].split()) for row in rows])
    length_bands = np.searchsorted(np.quantile(lengths, [0.25, 0.5, 0.75]), lengths, side="right")
    features = np.array([
        [kind in row["instruction_id_list"] for kind in instruction_types]
        + [len(row["instruction_id_list"]) == n for n in requirement_counts]
        + [length_band == band for band in range(4)]
        for row, length_band in zip(rows, length_bands)
    ], dtype=np.float64)
    full_counts = features.sum(axis=0)
    expected = full_counts * count / len(rows)
    weight = 1 / np.maximum(expected, 1)

    def error(counts):
        # Favor matching the full split's margins and retaining even rare instruction types.
        missing_types = (counts[..., :len(instruction_types)] == 0).sum(axis=-1)
        return ((counts - expected) ** 2 * weight).sum(axis=-1) + 10 * missing_types

    order = list(range(len(rows)))
    random.Random(VOICE_SEED).shuffle(order)
    chosen, remaining = order[:count], order[count:]
    counts = features[chosen].sum(axis=0)
    while remaining:
        exchanged = counts - features[chosen, None, :] + features[remaining][None, :, :]
        scores = error(exchanged)
        out, incoming = np.unravel_index(scores.argmin(), scores.shape)
        if scores[out, incoming] >= error(counts) - 1e-9:
            break
        counts = exchanged[out, incoming]
        chosen[out], remaining[incoming] = remaining[incoming], chosen[out]

    names = instruction_types + [f"{n}_requirements" for n in requirement_counts] + [
        f"prompt_length_quartile_{n}" for n in range(1, 5)
    ]
    profile = {
        name: {"full": int(full), "sample": int(sample)}
        for name, full, sample in zip(names, full_counts, counts)
    }
    return sorted(chosen), profile


def prepare_voice(cache, output, count=100):
    source = fetch(hub_url(VOICE_REPO, VOICE_REVISION, "ifeval/test-00000-of-00001.parquet"), cache / "ifeval.parquet")
    parquet = pq.ParquetFile(source)
    metadata = parquet.read(columns=["key", "prompt", "instruction_id_list", "kwargs"]).to_pylist()
    if len(metadata) != 345 or len({row["key"] for row in metadata}) != 345:
        raise ValueError("Unexpected VoiceBench IFEval source size or duplicate keys.")
    selected, profile = voice_sample(metadata, count)
    selected_rows = set(selected)
    examples = []
    offset = 0
    for batch in parquet.iter_batches(batch_size=16, columns=["audio"]):
        for index, audio in enumerate(batch.column(0).to_pylist(), start=offset):
            if index in selected_rows:
                row = metadata[index]
                audio_path = f"voicebench_ifeval/{row['key']}.wav"
                duration = as_wav(audio["bytes"], output / audio_path)
                examples.append({"id": str(row["key"]), "audio_path": audio_path, "duration_seconds": duration, **row})
        offset += batch.num_rows
    return examples, profile


def big_bench_sample(groups, per_category):
    rng = random.Random(0)
    selections = []
    for _, recordings in sorted(groups.items()):
        if len(recordings) < per_category:
            raise ValueError(f"Expected at least {per_category} recordings per category.")
        by_answer = defaultdict(list)
        for row in recordings:
            by_answer[row["official_answer"]].append(row["id"])
        answers = sorted(by_answer, key=lambda answer: (0, int(answer)) if answer.isdecimal() else (1, answer))
        for answer in answers:
            rng.shuffle(by_answer[answer])
        picked = []
        while len(picked) < per_category:
            picked.extend(by_answer[answer].pop() for answer in answers if by_answer[answer])
        selections.append(picked[:per_category])
    ids = tuple(item for group in zip(*selections, strict=True) for item in group)
    if ids[:len(VIBE_IDS)] != VIBE_IDS:
        raise ValueError("The expanded sample does not match the original vibe subset prefix.")
    return ids


def prepare_big_bench(cache, output, per_category=10):
    metadata_path = fetch(hub_url(AUDIO_REPO, AUDIO_REVISION, "metadata.jsonl"), cache / "metadata.jsonl")
    metadata = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
    groups = defaultdict(list)
    for record in sorted(metadata, key=lambda row: row["id"]):
        groups[record["category"]].append(record)

    matched = {}
    for category, recordings in sorted(groups.items()):
        url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/{BBH_REVISION}/bbh/{category}.json"
        questions = json.loads(fetch(url, cache / f"{category}.json").read_text())["examples"]
        if len(questions) != len(recordings) or len(questions) != 250:
            raise ValueError(f"Unexpected source size for {category}.")
        for question, recording in zip(questions, recordings):
            if question["target"] != recording["official_answer"]:
                raise ValueError(f"Source answer mismatch for audio ID {recording['id']}.")
            matched[recording["id"]] = (recording, question["input"] + ". Answer the question")
    if len(matched) != 1000:
        raise ValueError("Expected all 1,000 Big Bench Audio questions to match the source data.")

    def prepare_item(item_id):
        row, prompt = matched[item_id]
        source = row["file_name"]
        recording = fetch(hub_url(AUDIO_REPO, AUDIO_REVISION, source), cache / Path(source).name)
        audio_path = f"big_bench_audio/{item_id}.wav"
        duration = as_wav(recording.read_bytes(), output / audio_path)
        return {"id": str(item_id), "prompt": prompt, "audio_path": audio_path,
                "duration_seconds": duration, "category": row["category"], "official_answer": row["official_answer"]}

    selected = VIBE_IDS if per_category == 10 else big_bench_sample(groups, per_category)
    with ThreadPoolExecutor(max_workers=6) as workers:
        examples = list(workers.map(prepare_item, selected))
    if Counter(item["category"] for item in examples) != dict.fromkeys(groups, per_category):
        raise ValueError(f"The Big Bench Audio sample must contain {per_category} items per category.")
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--source-cache", type=Path, help="Reuse source downloads in this directory.")
    parser.add_argument("--expanded", action="store_true", help="Use all 345 IFEval prompts and 200 Big Bench Audio prompts.")
    args = parser.parse_args()
    name = "eval_sets_expanded" if args.expanded else "eval_sets"
    output = (args.output_dir or Path(__file__).resolve().parent / name).resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a new output directory.")
    if not shutil.which("ffmpeg"):
        parser.error("Install ffmpeg to produce the mono 16 kHz WAV files.")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_context = nullcontext(args.source_cache) if args.source_cache else tempfile.TemporaryDirectory()
    with cache_context as cache_dir, tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        staging = Path(scratch) / output.name
        for name in ("voicebench_ifeval", "big_bench_audio"):
            (staging / name).mkdir(parents=True)
        voice, profile = prepare_voice(cache, staging, 345 if args.expanded else 100)
        big_bench = prepare_big_bench(cache, staging, 50 if args.expanded else 10)
        for name, examples in (("voicebench_ifeval", voice), ("big_bench_audio", big_bench)):
            with (staging / f"{name}.jsonl").open("w", encoding="utf-8") as manifest:
                for item in examples:
                    manifest.write(json.dumps(item, ensure_ascii=False) + "\n")
        summary = {
            "voicebench_ifeval": {"count": len(voice), "seed": VOICE_SEED, "revision": VOICE_REVISION,
                                 "profile": profile},
            "big_bench_audio": {"count": len(big_bench), "seed": 0,
                                "selection": "Expanded Hugging Face vibe" if args.expanded else "Hugging Face vibe",
                                "revision": AUDIO_REVISION, "text_revision": BBH_REVISION,
                                "categories": Counter(item["category"] for item in big_bench)},
            "audio": {"sample_rate": 16000, "channels": 1, "encoding": "PCM16 WAV"},
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Prepared {len(voice)} VoiceBench and {len(big_bench)} Big Bench Audio pairs in {output}.")


if __name__ == "__main__":
    main()
