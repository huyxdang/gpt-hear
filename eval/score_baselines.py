"""Score the matched VoiceBench IFEval and Big Bench Audio responses on CPU."""

import argparse
from collections import Counter, defaultdict
import importlib
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unicodedata
from urllib.request import urlopen


VOICEBENCH_REVISION = "b56154172f2a57a43d29005de7d0471d748d70d1"
VOICEBENCH_FILES = (
    "ifeval.py",
    "base.py",
    "instruction_following_eval/instructions.py",
    "instruction_following_eval/instructions_registry.py",
    "instruction_following_eval/instructions_util.py",
)
SEED = 42
MODALITIES = ("speech", "text")
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
NUMBER_WORDS = {word: str(value) for value, word in enumerate(NUMBERS)}
CHOICES = {
    "formal_fallacies": {"valid", "invalid"},
    "navigate": {"yes", "no"},
    "web_of_lies": {"yes", "no"},
}
ANSWER_LABEL = re.compile(r"\b(?:the\s+)?(?:final\s+)?answer\s*(?:is\b\s*:?\s*|:\s*)")
OBJECTS = r"(?:objects?|items?|fruits?|vegetables?|musical instruments?)"
COUNT = r"(?:[0-9]+|" + "|".join(NUMBERS) + r")"


def load_scorer(directory):
    package = ModuleType("_gpt_hear_voicebench")
    package.__path__ = [str(directory)]
    sys.modules[package.__name__] = package
    return importlib.import_module(f"{package.__name__}.ifeval")


def fetch_scorer(directory):
    base = f"https://raw.githubusercontent.com/MatthewCYM/VoiceBench/{VOICEBENCH_REVISION}/src/evaluator"
    for name in VOICEBENCH_FILES:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(f"{base}/{name}", timeout=30) as response:
            path.write_bytes(response.read())


def read_rows(path, expected_count):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if len(rows) != expected_count or len({row["id"] for row in rows}) != expected_count:
        raise ValueError(f"Expected {expected_count} distinct IDs in {path}.")
    return rows


def report(correct, total):
    return {"correct": correct, "total": total, "accuracy": correct / total}


def score_voicebench(rows, scorer, modalities=MODALITIES):
    from langdetect import DetectorFactory

    DetectorFactory.seed = SEED
    inputs = scorer.read_prompt_list(rows)
    outcomes = [{"id": row["id"]} for row in rows]
    summary = {}
    for modality in modalities:
        random.seed(SEED)
        for row, example, outcome in zip(rows, inputs, outcomes, strict=True):
            # Apply the exact upstream response cleanup and strict checks to each pair.
            responses = scorer.read_prompt_to_response_dict([
                {"prompt": row["prompt"], "response": row[f"{modality}_answer"]},
            ])
            result = scorer.test_instruction_following_strict(example, responses)
            outcome[modality] = {
                "correct": result.follow_all_instructions,
                "checks": dict(zip(result.instruction_id_list, result.follow_instruction_list, strict=True)),
            }
        summary[modality] = report(sum(item[modality]["correct"] for item in outcomes), len(rows))
    return summary, outcomes


def parse_final_answer(text, category):
    text = re.sub(r"^\s*(?:[-+•>]\s+|#+\s+)?", "", text)
    text = re.sub(r"^(?:so|therefore|thus|in conclusion)[,:]\s*", "", text)
    text = text.strip(" \r\t'\"()[]{}.!?")
    if category == "object_counting":
        numeric = re.fullmatch(rf"({COUNT})(?:\s+{OBJECTS}(?:\s+in total)?)?", text)
        equation = re.search(rf"=\s*({COUNT})(?:\s+{OBJECTS})?(?:\s+in total)?$", text)
        statement = re.match(rf"^(?:i have|you have|there (?:are|is))\s+({COUNT})\s+{OBJECTS}(?:\s+in total)?(?:\s*[:.]|$)", text)
        match = numeric or equation or statement
        if match is None:
            return None
        count = match[1]
        return NUMBER_WORDS[count] if count in NUMBER_WORDS else str(int(count))
    text = re.sub(r"^\d+[.)]\s+(?=(?:yes|no|valid|invalid)\b)", "", text)
    if text in CHOICES[category]:
        return text
    if category == "formal_fallacies":
        match = re.match(r"^(?:the|this) argument is (deductively )?(not )?(valid|invalid)(?:[.!?,]|$)", text)
        if match:
            negated, choice = match[2], match[3]
            return ("invalid" if choice == "valid" else "valid") if negated else choice
    else:
        match = re.match(r"^(yes|no)\s*[,.:]\s+(.+)", text)
        if match and not re.match(r"(?:yes|no|or|but|maybe|perhaps)\b", match[2]):
            return match[1]
    return None


def normalize_answer(answer, category, questions=()):
    text = unicodedata.normalize("NFKC", answer).casefold().translate(str.maketrans("", "", "*_`"))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None

    explicit = {
        parsed for line in lines for match in ANSWER_LABEL.finditer(line)
        if (parsed := parse_final_answer(line[match.end():], category)) is not None
    }
    if explicit:
        return explicit.pop() if len(explicit) == 1 else None

    boundary = {parse_final_answer(line, category) for line in (lines[0], lines[-1])} - {None}
    if boundary or category != "web_of_lies":
        return boundary.pop() if len(boundary) == 1 else None

    subjects = set()
    for question in questions:
        if match := re.search(r"\bdoes ([\w' -]+?) tell the truth\b", question.casefold()):
            subjects.add(re.escape(match[1]))
    if not subjects:
        return None
    subject_pattern = "|".join(sorted(subjects))
    verdict = re.compile(
        rf"^(?:(?:so|therefore|thus|in conclusion)[,:]\s*)?(?:{subject_pattern})\s+"
        r"(?:(tells the truth|is telling the truth|is truthful)|(lies|is lying|does not tell the truth|is a liar))\b"
    )
    choices = set()
    for line in (lines[0], lines[-1]):
        for sentence in re.split(r"[.!?]\s+", line):
            if match := verdict.match(sentence.strip()):
                choices.add("yes" if match[1] else "no")
    return choices.pop() if len(choices) == 1 else None


def score_big_bench(rows, modalities=MODALITIES):
    outcomes = []
    groups = defaultdict(list)
    for row in rows:
        category = row["category"]
        expected = normalize_answer(row["official_answer"], category)
        if expected is None:
            raise ValueError(f"Unrecognized official answer for {row['id']}.")
        outcome = {"id": row["id"], "category": category, "expected": expected}
        for modality in modalities:
            response = row[f"{modality}_answer"]
            questions = [row["prompt"]]
            if modality == "speech" and "speech_transcript" in row:
                questions.append(row["speech_transcript"])
            parsed = normalize_answer(response, category, questions)
            outcome[modality] = {"correct": parsed == expected, "parsed": parsed}
            if parsed is None:
                outcome[modality]["unrecognized_response"] = response
        outcomes.append(outcome)
        groups[category].append(outcome)

    summary = {}
    for modality in modalities:
        correct = Counter(item["category"] for item in outcomes if item[modality]["correct"])
        summary[modality] = {
            **report(sum(correct.values()), len(outcomes)),
            "unrecognized": sum(item[modality]["parsed"] is None for item in outcomes),
            "by_category": {category: report(correct[category], len(groups[category])) for category in sorted(groups)},
        }
    return summary, outcomes


def score_run(output, voicebench_src=None, modalities=MODALITIES, *, voice_count=100, big_bench_count=40):
    voice_rows = read_rows(output / "voicebench_ifeval.jsonl", voice_count)
    bba_rows = read_rows(output / "big_bench_audio.jsonl", big_bench_count)
    with TemporaryDirectory() as temp:
        scorer_dir = voicebench_src or Path(temp)
        if voicebench_src is None:
            fetch_scorer(scorer_dir)
        voice, voice_items = score_voicebench(voice_rows, load_scorer(scorer_dir.resolve()), modalities)
    bba, bba_items = score_big_bench(bba_rows, modalities)
    summary = {
        "voicebench_ifeval": {"metric": "official_strict_prompt_accuracy", "scorer_revision": VOICEBENCH_REVISION,
                              "seed": SEED, **voice},
        "big_bench_audio": {"metric": "normalized_final_answer_accuracy", **bba},
    }
    for benchmark, outcomes in (("voicebench_ifeval", voice_items), ("big_bench_audio", bba_items)):
        with (output / f"{benchmark}_scores.jsonl").open("w", encoding="utf-8") as handle:
            for item in outcomes:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    result = json.dumps(summary, indent=2)
    (output / "scores.json").write_text(result + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory containing both benchmark response files")
    parser.add_argument("--voicebench-src", type=Path, help="Use a local copy of the pinned VoiceBench evaluator directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--speech-only", action="store_true")
    modes.add_argument("--include-stage2", action="store_true")
    parser.add_argument("--expanded", action="store_true", help="Expect 345 IFEval and 200 Big Bench Audio replies.")
    args = parser.parse_args()
    modalities = ("speech",) if args.speech_only else MODALITIES
    if args.include_stage2:
        modalities += ("stage2",)
    counts = {"voice_count": 345, "big_bench_count": 200} if args.expanded else {}
    print(json.dumps(score_run(args.output_dir, args.voicebench_src, modalities, **counts), indent=2))


if __name__ == "__main__":
    main()
