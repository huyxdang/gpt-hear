# Experiments

[Benchmark explorer](eval/benchmark-explorer.html) · [Web of Lies A](eval/web-of-lies-a.html) · [Web of Lies B and C](eval/web-of-lies-bc.html) · [Saved results](eval/experiment-results/) · [Shuffled audio](eval/experiment-results/stage2-audio-swaps.csv)

The snapshot in `eval/experiment-results/` mirrors the run names below. It includes answers, scores and configurations. The HTML reports work offline. Audio playback requires the original recordings in `data/eval_sets_expanded/`.

## Stage 2 checkpoint comparison · 2026-12-17

Completed · [Explore the individual replies](eval/benchmark-explorer.html) · [Modal run](https://modal.com/apps/dxuanhuy2003/main/ap-cI6zGFfmkz06tzvkUE4WvS)

Does lower dev loss predict more correct spoken answers? We compared three saved projectors from one pass through the same training run, `ced277dcb34f`. The encoder and Qwen3-4B stayed frozen. We generated only the 5K and 15K replies, matching the 30K manifests, prompts, decoding settings, and batch size of 24. We reused 30K replies and Luna judgments, including cached verdicts for identical grading requests. The scores below use the custom GPT-6 Luna rubric throughout.

| Training clips | Dev loss | Dev word F1 | VoiceBench IFEval | Big Bench Audio |
| ---: | ---: | ---: | ---: | ---: |
| 5,000 | 1.1435 | 38.52% | 53/345 (15.4%) | 60/200 (30.0%) |
| 15,000 | 1.0994 | 38.98% | 62/345 (18.0%) | 61/200 (30.5%) |
| 30,000 | 1.0788 | 40.31% | 72/345 (20.9%) | 61/200 (30.5%) |

Dev loss used 500 examples and dev F1 used 24 generated answers. The benchmark comparison tracks matched questions. A gain means the earlier reply failed and the later one passed. A loss is the reverse.

| Benchmark | Clips | Gained | Lost | Net passes | Change (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| voicebench_ifeval | 5K → 15K | 33 | 24 | +9 | +2.6 |
| voicebench_ifeval | 15K → 30K | 32 | 22 | +10 | +2.9 |
| voicebench_ifeval | 5K → 30K | 39 | 20 | +19 | +5.5 |
| big_bench_audio | 5K → 15K | 13 | 12 | +1 | +0.5 |
| big_bench_audio | 15K → 30K | 5 | 5 | +0 | +0.0 |
| big_bench_audio | 5K → 30K | 14 | 13 | +1 | +0.5 |

| Category | 5K | 15K | 30K |
| --- | ---: | ---: | ---: |
| Change Case | 13/66 | 14/66 | 20/66 |
| Combination | 1/20 | 0/20 | 0/20 |
| Detectable Content | 4/23 | 6/23 | 3/23 |
| Detectable Format | 12/88 | 17/88 | 12/88 |
| Keywords | 16/106 | 18/106 | 22/106 |
| Length Constraints | 8/90 | 12/90 | 13/90 |
| Punctuation | 3/33 | 1/33 | 2/33 |
| Opening and closing | 8/45 | 11/45 | 17/45 |
| Formal Fallacies | 25/50 | 27/50 | 25/50 |
| Navigation | 14/50 | 20/50 | 24/50 |
| Object Counting | 19/50 | 14/50 | 12/50 |
| Web of Lies | 2/50 | 0/50 | 0/50 |

As dev loss fell, VoiceBench improved by 5.5 percentage points from 5K to 30K. The one additional Big Bench Audio pass at 30K versus 5K hides offsetting changes. Navigation gained ten passes, object counting lost seven, and Web of Lies lost two. Formal Fallacies stayed at 25/50 with four gains and four losses. VoiceBench categories overlap.

Training examples and optimizer steps increased together. This comparison cannot isolate the effect of dataset diversity. VoiceBench judgments remain provisional. The earlier expanded evaluation table uses the 30K checkpoint. The new raw replies and verdicts are stored locally under `eval/results/ced277dcb34f-compare-*/`.

**Run details** — Repository base `f5fb61b` with local evaluation changes. The local `eval/run_baselines.py` function `evaluate_to_volume` ran on H100s with expanded sets, seed 42, greedy decoding, thinking disabled and limits of 1,024 tokens for VoiceBench and 768 for Big Bench Audio. Checkpoints are `ced277dcb34f/clips-{5000,15000,30000}.safetensors`. Per-job `run_config.json` files include model revisions and hashes. The 30K reference is in `eval/results/expanded-ced277dcb34f/`. See [the original grading comparison](eval/baselines.md) for the custom Luna criteria.

The first comparison check expected both benchmarks in each job config. A second check compared the Big Bench Audio suffix against VoiceBench. Grading resumed from cache using each benchmark's own 30K config after verifying the matching parameters. Luna connection and response errors were resolved by resuming at lower concurrency and retrying four remaining requests. All 1,090 new answers have verdicts. We saved 820 new judgments and reused 270 exact request matches. No GPU jobs were repeated.

## Web of Lies reply audit · 2026-12-17

Completed · `ced277dcb34f` · [Saved replies](eval/benchmark-explorer.html) · [Prompt construction](eval/benchmark_inference.py#L17)

Why did 30K get 0/50? We counted the exact answers on all 50 Web of Lies items and checked the references, other categories and typed control. No new inference or grading.

| Expected | Replied 3 (including “The answer is 3.”) | Replied 4 |
| --- | ---: | ---: |
| Yes | 19 | 6 |
| No | 18 | 7 |

33 bare 3s, four sentences giving 3, and 13 bare 4s. None answered Yes or No. Example 911 expects No and all three Stage 2 checkpoints answered 4. Typed Qwen passed 40/50 with Luna. The 15K replies also all gave numbers. Treat the 5K score of 2/50 cautiously. On #912 Luna accepted “1” for Yes with no explicit mapping in the prompt.

Navigation also had 25 Yes and 25 No labels. The 30K projector produced 49 affirmative replies and one numeric response. Its 24/50 therefore hides a strong response bias. On Formal Fallacies it produced 46 INVALID and 4 VALID.

The shared Big Bench Audio suffix asks for “a single choice or number.” That is a plausible contributor, but typed Qwen saw it too. Next controlled test proposed only: compare the saved 30K baseline with the suffix removed and with an explicit Yes/No instruction, holding the recordings, checkpoint, system prompt and decoding fixed. Report response format, Yes/No counts and correct answers by reference class. Keep these diagnostic variants separate from the original benchmark. If performance stays poor, compare a separate transcription of each recording fed to typed Qwen against the reference text and direct audio.

## Experiment A · Web of Lies prompt sensitivity · 2026-12-17

Completed · [Inspect the 50 matched prompts and all 200 answers](eval/web-of-lies-a.html) · [Modal run](https://modal.com/apps/dxuanhuy2003/main/ap-2xetrQXIszfg1FYrCoaOYN)

Does the choice-or-number suffix explain the 30K checkpoint's 0/50? A1 reuses saved answers from `expanded-ced277dcb34f`. A2–A4 use identical projected audio from the same 50 recordings. The original audio batch padding is preserved. Generation batches contain only Web of Lies examples for the new conditions, whereas A1 included other categories. System instruction unchanged across all four conditions, including the request to return only the final answer. A4 changes the wording without enabling Qwen thinking mode.

| Variant | Added instruction | Correct on Yes | Correct on No | Luna total |
| --- | --- | ---: | ---: | ---: |
| A1 | Give only the final answer as a single choice or number. | 0/25 | 0/25 | 0/50 (0%) |
| A2 | None | 13/25 | 9/25 | 22/50 (44%) |
| A3 | Answer only Yes or No. | 4/25 | 24/25 | 28/50 (56%) |
| A4 | Think through each statement before answering Yes or No. | 3/25 | 24/25 | 27/50 (54%) |

A1 gave only 3 or 4. A2 produced longer answers with 13 starting with Yes, none starting with No and 37 other openings. A3 returned 5 Yes and 45 No. Direct comparison of A3 with the answer key agreed with Luna on every item. A4 started 47 replies with No and 3 with Yes. On #911 (correct answer No), A1 gave 4, A2 said Yes, and A3 and A4 said No.

The prompt strongly affected response format. A3 beat always answering No by just three questions, gaining four correct Yes answers and losing one No. These results do not establish reliable reasoning. Keep prompt variants separate from benchmark scores. Next diagnostic proposed only — compare speech transcripts to the recorded questions, especially names and negations.

Run `modal run -m eval.web_of_lies_a::run_a` with a fresh output directory. The initial duplicate entrypoint error occurred before GPU allocation and was resolved by renaming the entrypoint. [Runner](eval/web_of_lies_a.py) uses one H100, seed 42, frozen Qwen3-4B and FastConformer, `ced277dcb34f/clips-30000.safetensors`, greedy decoding, up to 768 tokens, and source batches of 24. Local artifacts under `eval/results/web-of-lies-A-ced277dcb34f/` include config, answers and grades. The same GPT-6 Luna Big Bench Audio rubric used 136 new judgments and 64 cached matches including A1. No retraining.

## Experiments B and C · Web of Lies · 2026-12-17

Completed · [Inspect the matched transcripts, answers and Luna verdicts](eval/web-of-lies-bc.html) · [Experiment A](eval/web-of-lies-a.html) · [Modal run](https://modal.com/apps/dxuanhuy2003/main/ap-uZ6kUf2rcmfrkSJLXsQfS0)

### B — Can the projectors still transcribe the question?

We supplied the same 50 Web of Lies recordings and the Stage 1 instruction “Transcribe this audio. Output only the transcript.” to each checkpoint. We compared the full output to the supplied written prompt. WER is the sum of word edits divided by 1,588 reference words, lowercased and tokenized with `[a-z0-9']+`. A name matches when its exact spelling survives a word-level Levenshtein alignment. The sequence check extracts the five occurrences of “lies” or “tells the truth” in order. It ignores identities and does not establish understanding.

| Projector | Word error rate | Exact name mentions | All five predicates preserved | Output under half reference length |
| --- | ---: | ---: | ---: | ---: |
| Stage 1 | 313/1588 (19.7%) | 196/500 | 47/50 | 0/50 |
| Stage 2 · 30K | 1142/1588 (71.9%) | 52/500 | 10/50 | 32/50 |

Stage 1 often spelled names differently. Stage 2 sometimes answered instead of transcribing. On #911 it returned “Yes, William tells the truth.” We cannot conclude that the encoder lost the information. This probe measures the model’s ability to produce a transcript on request.

### C — Which path answers correctly?

Same recordings and questions, 25 Yes and 25 No. C1 uses the reference text. C2 passes each raw transcription output unchanged to typed Qwen, including any incomplete responses. C3 uses direct Stage 2 audio. A1 is the original choice-or-number suffix. A3 is “Answer only Yes or No.” Columns in parentheses show correct answers on the Yes and No subsets respectively, each out of 25.

| Path | A1 Luna | A1 (Yes, No) | A3 Luna | A3 (Yes, No) |
| --- | ---: | ---: | ---: | ---: |
| C1 · Reference text | 40/50 (80%) | 22, 18 | 28/50 (56%) | 4, 24 |
| C2 · Stage 1 transcript | 5/50 (10%) | 3, 2 | 25/50 (50%) | 0, 25 |
| C2 · Stage 2 transcript | 17/50 (34%) | 14, 3 | 26/50 (52%) | 18, 8 |
| C3 · Direct Stage 2 audio | 0/50 (0%) | 0, 0 | 28/50 (56%) | 4, 24 |

A3 reduced typed accuracy by 24 percentage points and increased direct audio accuracy by 56 points relative to A1. Both gave 45 No answers, yet disagreed on eight questions. A3 answers were all explicit, and direct comparison to the key agreed with Luna on all 200. With A1, 36 of the Stage 1 transcript responses were bare 3 or 4. Stage 1 transcripts were uppercase and lacked punctuation, so the reference-to-transcript gap mixes formatting and recognition errors. The results do not isolate an audio-only failure. The direct audio result under A3 beats always answering No by three items. Avoid using it as evidence of reliable reasoning.

**Reproduction** — [Runner](eval/web_of_lies_bc.py) via `modal run -m eval.web_of_lies_bc::run_bc` with a fresh output directory. Repo base `f5fb61b` with local evaluation changes. Stage 1 `1125ba8ef374/epoch-1.safetensors` and Stage 2 `ced277dcb34f/clips-30000.safetensors`. Same frozen FastConformer and Qwen3-4B, seed 42, H100, original audio batches of up to 24, greedy decoding with thinking disabled, 192 transcription tokens and 768 answer tokens. Hashes and exact instructions are in local `eval/results/web-of-lies-BC-ced277dcb34f/config.json`. See also `answers.jsonl`, `graded.json` and `summary.json` there.

Reused A1 typed and A1/A3 direct answers. Generated 100 transcription outputs and 250 new answers. Scored all 400 answer conditions against the original question and official answer with the same GPT-6 Luna rubric, using 84 new judgments and 316 exact cache hits. No retraining or Experiment D. Modal reported the A and B/C apps stopped with zero tasks and zero active containers at verification.
