# Stage 2 evaluation plan

Measure how well the Stage 2 checkpoint follows instructions and answers reasoning questions from speech. Qwen3-4B stays frozen, and typed input bypasses the audio projector.

## Benchmarks

| Benchmark | Items per pass | What it tests | Score |
| --- | ---: | --- | --- |
| [VoiceBench IFEval](https://github.com/MatthewCYM/VoiceBench) | 100 of 345 | Following spoken instructions with checkable requirements | Strict prompt accuracy. A response passes when it satisfies every requirement in the prompt. |
| [Big Bench Audio](https://huggingface.co/datasets/ArtificialAnalysis/big_bench_audio) | 40 of 1,000 | Reasoning across formal fallacies, navigation, object counting, and web of lies, with 10 questions per category | Answer accuracy overall and by category. [Scoring methodology](https://huggingface.co/blog/big-bench-audio-release) |

The VoiceBench sample uses seed 42 and is selected to approximate the full split’s instruction-type, instruction-count, and prompt-length distributions. Big Bench Audio uses Hugging Face’s fixed [vibe subset](https://github.com/huggingface/speech-to-speech/blob/main/docs/vibe-checks.md#question-selection), balanced across four categories and sampled by answer.

Run `python data/prepare_stage2_eval.py` with `numpy`, `pyarrow`, and `ffmpeg` installed to prepare the two JSONL manifests, the selection summary, and 16 kHz mono WAV files under `data/eval_sets/`.

## Test conditions

Run the Stage 2 checkpoint on the spoken prompts and generate text responses in no-thinking mode. Score the first response to each item (pass@1), for **140 responses total**. Report the results as subset scores.

## Recorded baselines

The [baseline report](eval/baselines.md) records the Stage 1 speech pipeline and Qwen3-4B text results on the same 140 prompts, with exact model revisions, decoding settings, and scoring rules.
