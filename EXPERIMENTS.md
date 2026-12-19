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

## Stage 1 Whisper + Emotion alignment (`4929f70165eb`) · 2026-12-19

Completed (with one earlier stopped H100 run and one smoke test) · [Plan](plan.md) · [Trainer](train/stage1_whisper.py) · [Training run](https://modal.com/apps/dxuanhuy2003/main/ap-CVw5tq7r7OHy5E94f0qDpl) · [Test eval run](https://modal.com/apps/dxuanhuy2003/main/ap-7NBT6UZoYbgtbz2GqGA6Bu)

**Question:** Can a frozen `openai/whisper-large-v3` encoder paired with a 4x frame-stacking 2-layer MLP projector (`50 Hz → 12.5 Hz`, `19,676,160` trainable FP32 params) pass **both** accurate speech transcription (`≤ 8%` WER on LibriSpeech) and vocal emotion (`≥ 70%` 6-class accuracy on unseen CREMA-D speakers; random = `16.7%`) into frozen `Qwen/Qwen3-4B`?

**Baseline & what changed:** Replaced the previous Stage 1 FastConformer + single `nn.Linear(512, 2560)` projector (`train/stage1.py`, ASR-only) with frozen `Whisper-large-v3` + `LayerNorm(5120) → Linear(5120, 2560) → GELU → Linear(2560, 2560)`. Added joint ASR + speech emotion training with **per-example loss averaging** (so 2-token emotion targets receive equal weight to ~35-token transcripts). Fixed: `Qwen/Qwen3-4B` (`bfloat16`, SDPA, thinking disabled), LibriSpeech (`train-clean-100` 28,539 / `dev-clean` 128-clip fixed sample / `test-clean` 2,620), seed `42`.

### Run log (including smoke & stopped runs)

| Run ID | Status | Hardware | Setup / Changes | Outcome | Modal App |
| --- | --- | --- | --- | --- | --- |
| `prepare_emotion` | Completed | CPU (4c, 16 GB) | `cfahlgren1/crema-d` Parquet → 16 kHz mono FLAC, speaker-disjoint 80/10/10 (`73 / 9 / 9` actors) | `5,967` train / `737` dev / `738` test (`0` skipped) in `gpt-hear-emotion-data` | [ap-OP2eIYGd2CQTHMZbAcPJ40](https://modal.com/apps/dxuanhuy2003/main/ap-OP2eIYGd2CQTHMZbAcPJ40) |
| `17663fb3d475` | Completed (smoke) | H100 80GB | 1-step pipeline verification (`--max-steps 1 --batch-size 2 --dev-examples 2`) | Passed (`batch_loss=7.7607`, `11.45 GiB` VRAM, checkpoint saved) | [ap-YYwxobjZWfxX2GUNsJRxuf](https://modal.com/apps/dxuanhuy2003/main/ap-YYwxobjZWfxX2GUNsJRxuf) |
| `faced9aeb3d6` | **Stopped at step 600** | H100 80GB | 3 epochs, batch 16, no feature cache, epoch-end checkpoints only | Aborted at 37m38s by Modal (`GRPCError: workspace ac-egB288Nuk1ikJShn8FeWsy is disabled`). Step 500 dev: WER `127.83%`, CREMA-D `48.03%` (`354/737`, `49.24%` macro). No checkpoint saved. | [ap-jpF8C58ZRVwql2gGWPtjvM](https://modal.com/apps/dxuanhuy2003/main/ap-jpF8C58ZRVwql2gGWPtjvM) |
| `4929f70165eb` | **Completed** | A100-80GB PCIe | Added `/tmp` Whisper feature cache, mid-epoch checkpointing every 250 steps, `--resume-checkpoint`; 3 epochs, batch 16, `lr=3e-4`, `emotion-oversample=2` (`29.5%` emotion / `70.5%` ASR) | Finished in 2h31m (`141,404` cache hits / `35,375` misses). Best dev at step 7,560 (`4.43%` WER, `81.95%` emotion). | [ap-CVw5tq7r7OHy5E94f0qDpl](https://modal.com/apps/dxuanhuy2003/main/ap-CVw5tq7r7OHy5E94f0qDpl) |
| `4929f70165eb` (test) | **Completed** | A100-80GB PCIe | `--test-checkpoint 4929f70165eb/best.safetensors` on full `test-clean` + `crema_d/test` | Finished in 17m43s: **`4.09%` WER** (`2,620` clips) and **`69.78%` emotion** (`515/738`, `69.99%` macro). | [ap-7NBT6UZoYbgtbz2GqGA6Bu](https://modal.com/apps/dxuanhuy2003/main/ap-7NBT6UZoYbgtbz2GqGA6Bu) |

### Epoch progression (`4929f70165eb` on A100-80GB)

| Checkpoint / Step | Train Loss (avg) | LibriSpeech `dev-clean` (128) | CREMA-D `dev` (737, 9 actors) | Dev Emotion Macro | Combined (`emo − wer`) | Speed (`clips/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 500 (Epoch 1) | 2.6529 | 106.62% (`loss 2.9855`) | 60.24% (`444/737`, `loss 0.3686`) | 60.94% | −0.4637 | 14.66 |
| Step 1,000 (Epoch 1) | 2.0783 | 9.85% (`loss 0.2313`) | 71.23% (`525/737`, `loss 0.2979`) | 71.96% | 0.6139 | 11.56 |
| Epoch 1 (Step 2,530) | 0.9308 | 6.18% (`loss 0.1384`) | 79.92% (`589/737`, `loss 0.2321`) | 80.33% | 0.7374 | 10.72 |
| Epoch 2 (Step 5,060) | 0.1004 | 4.86% (`loss 0.1182`) | 80.46% (`593/737`, `loss 0.2651`) | 80.86% | 0.7639 | 22.80 |
| **Best (Epoch 3, Step 7,560)** | 0.0339 | **4.43%** (`loss 0.1228`) | **81.95%** (`604/737`, `loss 0.3545`) | **82.34%** | **0.7753** | 22.96 |
| Epoch 3 (Step 7,590) | 0.0339 | 4.74% (`loss 0.1242`) | 81.82% (`603/737`, `loss 0.3468`) | 82.14% | 0.7708 | 22.96 |

### Held-out test evaluation (`4929f70165eb/best.safetensors`)

| Split | Metric | Score | Breakdown |
| --- | --- | ---: | --- |
| LibriSpeech `test-clean` (`2,620` clips / `52,576` words) | WER | **4.09%** | `loss 0.1206` · S `1,817` / D `154` / I `178` |
| CREMA-D `test` (`738` clips / `9` unseen actors) | Accuracy / Macro | **69.78%** / **69.99%** | `515/738` · `0` unknown · `loss 0.6132` |

Per-class CREMA-D `test` accuracy: `neutral` **78.7%** (`108` clips), `angry` **78.6%** (`126`), `happy` **76.2%** (`126`), `disgust` **68.3%** (`126`), `fear` **63.5%** (`126`), `sad` **54.8%** (`126`).

### Observations vs. interpretations & limitations

- **Observations:** Alignment underwent a sharp phase transition between steps 750 and 1,000 (dev WER fell `114.87% → 9.85%`; emotion rose `60.52% → 71.23%`). Local `/tmp` Whisper feature caching doubled Epoch 2–3 throughput (`10.72 → 22.96 clips/s`) and cut full 737-clip dev-emotion eval to `~14s`. Dev emotion accuracy peaked at `81.95%` while dev emotion cross-entropy rose from `0.2321` (Epoch 1) to `0.3545` (Epoch 3). On the 9 unseen test actors, accuracy landed at `69.78%` (`69.99%` macro), with `sad` lowest (`54.8%`).
- **Interpretations & limitations:** Both Stage 1 exit criteria passed (`4.09%` WER vs. `≤ 8%` target; `~70%` unseen-actor emotion vs. `16.7%` random). Rising dev emotion NLL after Epoch 1 alongside the `81.95% → 69.78%` dev-to-test gap indicates mild overfitting to the 73 CREMA-D training actors by Epoch 3 (and 9-actor split variance); 2 epochs or light MLP dropout is preferable for future Stage 1 reruns. Both datasets are scripted studio recordings, so spontaneous/noisy call-center speech remains untested until Stage 2.
- **Decision / next step:** Promote `4929f70165eb/best.safetensors` as the Stage 1 base checkpoint for Phase 1 Stage 2 (Qwen3-4B LoRA + emotion-aware call-center responses + multi-turn + Stage 1 replay).

**Reproduction & artifacts:** Base commit `d6409d4` plus local caching/checkpointing/A100 edits in [train/stage1_whisper.py](train/stage1_whisper.py) (committed at `303059f`). Saved local snapshots: [config.json](eval/experiment-results/stage1-whisper-4929f70165eb/config.json) and [crema_d_meta.json](eval/experiment-results/stage1-whisper-4929f70165eb/crema_d_meta.json). Checkpoints (`epoch-1..3.safetensors`, `latest.safetensors`, `best.safetensors`) are stored on Modal volume `gpt-hear-stage1-whisper-runs` under `4929f70165eb/`. Command: `modal run train/stage1_whisper.py::train --epochs 3 --emotion-oversample 2 --dev-examples 128 --emotion-dev-examples -1 --eval-every 250`, followed by `modal run train/stage1_whisper.py::train --test-checkpoint 4929f70165eb/best.safetensors`.

## Stage 2a Whisper + LoRA spoken Q&A baseline (`993f94b4d36e`) · 2026-12-19

Completed · [Plan](plan.md#stage-2a--spoken-qa--lora-baseline-trainstage2_whisperpy) · [Trainer](train/stage2_whisper.py) · [Config](eval/experiment-results/stage2a-whisper-993f94b4d36e/config.json) · [Training run](https://modal.com/apps/dxuanhuy2003/main/ap-1i7T5IWahNzD3hrucZKlZo) · [Test eval run](https://modal.com/apps/dxuanhuy2003/main/ap-LXhgPxEg9qLZtPoIT5AlFu)

**Question:** Does upgrading Stage 2 from FastConformer + frozen Qwen (`ced277dcb34f`, `1.0788` VoiceAssistant dev loss, `42.0%` VoiceBench IFEval strict, `71.9%` Web of Lies WER collapse) to frozen `Whisper-large-v3` + Stage 1 4x MLP (`4929f70165eb/best.safetensors`) + `Qwen3-4B` LoRA (`r=16, alpha=32`) + 15% Stage 1 replay improve spoken Q&A while preserving word fidelity (`≤ 6%` WER) and vocal emotion (`≥ 65–70%` CREMA-D)?

**Setup:** Base commit `25f9c55` with new [train/stage2_whisper.py](train/stage2_whisper.py). Trainable params: `52,706,304` (`33,030,144` LoRA at `lr=2e-4` + `19,676,160` projector at `lr=5e-5`), AdamW (`wd=0.01`), 5% warmup + cosine decay to 10%, per-example training loss, `batch_size=8` × `grad_accum=2` (effective `16`), gradient checkpointing, `/tmp` Whisper feature cache, `A100-80GB`, seed `42`. Data per epoch (`35,300` clips): `30,000` VoiceAssistant-400K (`gpt-hear-stage2-data`) + `2,650` LibriSpeech `train-clean-100` replay + `2,650` CREMA-D `train` replay (`15%` replay). Dev eval every `250` optimizer steps on `500` VoiceAssistant dev (`24` preview F1) + `128` LibriSpeech `dev-clean` + `737` CREMA-D `dev`.

### Run log

| Run | Status | Hardware | Setup | Outcome | Modal App |
| --- | --- | --- | --- | --- | --- |
| `705e06a2fea0` | Completed (smoke) | A100-SXM4-80GB | 1-step verification (`--max-steps 1 --batch-size 2 --grad-accum 1`, 2 dev clips each) | Passed in 2m43s (`10.06 GiB` VRAM, `batch_loss=2.7959`, `qa_loss=2.2390`, `dev_wer=6.82%`, `dev_emotion=100%` [2/2]) | [ap-8zXEwjaGxbn8Dii5QZCjVr](https://modal.com/apps/dxuanhuy2003/main/ap-8zXEwjaGxbn8Dii5QZCjVr) |
| `993f94b4d36e` | **Completed** | A100-80GB PCIe | 1 epoch (`2,207` steps), `--stage1-checkpoint 4929f70165eb/best.safetensors --batch-size 8 --grad-accum 2 --lora-lr 2e-4 --projector-lr 5e-5 --eval-every 250` | Finished in 3h0m16s (`27.34 GiB` peak VRAM, `16,667` cache hits / `36,665` misses). Every eval set a new best; final `epoch-1` / `best`: `qa_loss=1.0261`, `dev_wer=4.51%`, `dev_emotion=81.14%`. | [ap-1i7T5IWahNzD3hrucZKlZo](https://modal.com/apps/dxuanhuy2003/main/ap-1i7T5IWahNzD3hrucZKlZo) |
| `993f94b4d36e` (test) | **Completed** | A100-80GB PCIe | `--test-checkpoint 993f94b4d36e/best` on full `test-clean` + `crema_d/test` + `voiceassistant/dev` | Finished in 29m26s: **`4.41%` WER** (`2,620` clips), **`70.05%` emotion** (`517/738`, `70.35%` macro), **`1.0261` QA dev loss** (`36.02%` F1 on 32 previews). | [ap-LXhgPxEg9qLZtPoIT5AlFu](https://modal.com/apps/dxuanhuy2003/main/ap-LXhgPxEg9qLZtPoIT5AlFu) |

### Dev progression (`993f94b4d36e`, Epoch 1)

| Step | Q&A Dev Loss (`500`) | Q&A F1 (`24`) | LibriSpeech `dev-clean` WER (`128`) | CREMA-D `dev` Acc (`737`) | CREMA-D Macro | Gate (`WER ≤ 8%`, `Emo ≥ 65%`) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 250 | 1.1193 | 24.31% | 5.62% | 73.00% (`538/737`) | 73.58% | Pass |
| 500 | 1.0930 | 26.31% | 5.54% | 78.70% (`580/737`) | 79.09% | Pass |
| 750 | 1.0738 | 31.24% | 5.22% | 78.43% (`578/737`) | 78.90% | Pass |
| 1,000 | 1.0590 | 31.92% | 4.90% | 79.38% (`585/737`) | 79.62% | Pass |
| 1,250 | 1.0472 | 33.09% | 4.86% | 78.97% (`582/737`) | 79.40% | Pass |
| 1,500 | 1.0370 | 36.65% | 4.82% | 80.19% (`591/737`) | 80.59% | Pass |
| 1,750 | 1.0314 | 34.97% | 4.70% | 80.73% (`595/737`) | 80.94% | Pass |
| 2,000 | 1.0281 | 35.47% | 4.51% | 80.73% (`595/737`) | 81.12% | Pass |
| **2,207 (best)** | **1.0261** | **35.28%** | **4.51%** | **81.14%** (`598/737`) | **81.54%** | **Pass** |

### Held-out test evaluation vs. baselines (`993f94b4d36e/best`)

| Benchmark (Split) | Stage 1 Whisper (`4929f70165eb`) | Old Stage 2 FastConformer (`ced277dcb34f`) | **Stage 2a Whisper + LoRA (`993f94b4d36e`)** | Delta vs. baseline |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech `test-clean` (`2,620` clips / `52,576` words) | 4.09% WER | — *(71.9% WER on Web of Lies)* | **4.41% WER** (`loss 0.1282`, S `1,963`/D `162`/I `194`) | +0.32 pp vs. Stage 1 *(target ≤ 6%)* |
| CREMA-D `test` (`738` clips / `9` unseen actors) | 69.78% (`69.99%` macro) | — | **70.05%** (`70.35%` macro, `517/738`, `0` unknown) | **+0.27 pp** vs. Stage 1 *(target ≥ 65–70%)* |
| VoiceAssistant-400K `dev` (`500` clips) | — | 1.0788 loss (`40.31%` F1 on `24`) | **1.0261 loss** (`36.02%` F1 on `32`) | **−0.0527 loss** vs. old Stage 2 |
| VoiceBench IFEval (`345` prompts, strict rules) | — | 145/345 (42.0%) | **38/345 (11.01%)** | **−31.0 pp** vs. old Stage 2 *(regression)* |
| Big Bench Audio (`200` prompts, answer match) | — | 60/200 (30.0%) | **68/200 (34.00%)** (`31` unrecognized) | **+4.0 pp** vs. old Stage 2 |

Per-class CREMA-D `test` accuracy (`993f94b4d36e/best`): `neutral` **82.4%** (`108` clips), `angry` **79.4%** (`126`), `happy` **75.4%** (`126`), `disgust` **68.3%** (`126`), `fear` **61.1%** (`126`), `sad` **55.6%** (`126`).

Big Bench Audio per-category deterministic accuracy (`993f94b4d36e/best`, [Modal run](https://modal.com/apps/dxuanhuy2003/main/ap-sLpmdnobP0prTOLjMjJl82), [eval/run_whisper_benchmarks.py](eval/run_whisper_benchmarks.py), `A100-80GB`, `batch_size=16`, 30s window chunking for clips >30s):
- Formal Fallacies: **21/50 (42.0%)** · Navigate: **22/50 (44.0%)** · Object Counting: **9/50 (18.0%)** · Web of Lies: **16/50 (32.0%)** *(vs. `0/50` on old Stage 2 `ced277dcb34f`)*.
- *(Note: `eval/judge_big_bench.py` hardcodes 40 rows, so GPT-6 Luna grading was not run on the 200-prompt expanded set.)*

### Observations vs. interpretations & limitations

- **Observations:**
  - Q&A dev loss decreased monotonically (`1.1193 → 1.0261`), LibriSpeech `test-clean` WER held at `4.41%`, and CREMA-D `test` emotion rose to `70.05%` (`70.35%` macro, `0` unknown).
  - On Big Bench Audio (`200`), Stage 2a improved over old Stage 2 (`30.0% → 34.0%`), with Web of Lies jumping `0/50 → 16/50`.
  - On VoiceBench IFEval (`345`, strict rules), Stage 2a **regressed sharply** (`42.0% → 11.01%`). Inspecting sample replies (`#1001`, `#1005`, `#1019`, `#1040`, `#1051`, `#1069`, `#1072`, `#1075`) showed the model **heard the spoken prompts accurately**, but consistently generated short 2–4 sentence spoken-style replies, ignored strict formatting/length constraints (e.g., all-lowercase on `#1051`, 400–500 word minimums on `#1069`/`#1072`), and even emitted `"I am a voice assistant and cannot write a resume."` (`#1040`).
- **Interpretations & limitations:**
  - Adding LoRA + 15% Stage 1 replay completely solved acoustic/word/emotion forgetting (`4.41%` WER, `70.05%` CREMA-D, `+4 pp` Big Bench Audio).
  - However, training `Qwen3-4B` LoRA (`r=16, lr=2e-4`) exclusively on short VoiceAssistant-400K replies (max 192 tokens, stripped of formatting, containing voice-assistant refusals) with **zero text instruction-following replay** caused LoRA to overwrite Qwen's native formatting/constraint-following behavior (whereas old Stage 2 kept Qwen frozen).
- **Decision / next step:** Test `993f94b4d36e/best` live in `demo/whisper_agent.py` to judge real conversational quality; for **Stage 2b**, use gentler LoRA (`r=8`, lower LR) and include **text instruction-following replay** (plus filter `"voice assistant"` refusals) alongside paired call-center emotion + multi-turn data so Qwen keeps strict instruction-following while gaining call-center empathy.

**Artifacts:** Checkpoints (`latest/`, `epoch-1/`, `best/`, each with `projector.safetensors`, `lora/`, and `meta.json`), `dev_previews/step-*.jsonl`, and `config.json` are on Modal volume `gpt-hear-stage2-whisper-runs` under `993f94b4d36e/`. Local config & benchmark outputs: [config.json](eval/experiment-results/stage2a-whisper-993f94b4d36e/config.json) and `eval/results/stage2a-whisper-993f94b4d36e/`.

## Stage 2b English Call-Center Specialization (`83f009d81ad8`) · 2026-12-19

Completed · [Plan](plan.md#stage-2b--call-center-emotion--multi-turn-specialization) · [Data generator](data/prepare_stage2b_callcenter.py) · [Trainer](train/stage2b_callcenter.py) · [Config](eval/experiment-results/stage2b-whisper-83f009d81ad8/config.json) · [Training run](https://modal.com/apps/dxuanhuy2003/main/ap-72jlJUcAALhpFWiK9Rb0nP) · [Held-out test](https://modal.com/apps/dxuanhuy2003/main/ap-J82blWknvgUMB87Sv2Ry2M) · [Benchmarks](https://modal.com/apps/dxuanhuy2003/main/ap-Vnk9RT3hHdWcpuXfmxCnJk)

**Question:** Starting fresh from Stage 1 (`4929f70165eb/best.safetensors`), can gentler LoRA (`r=8, alpha=16`, `lora_lr=1e-4`, `proj_lr=3e-5`) + refusal-filtered VoiceAssistant + 4,000 text instruction-following replay + paired call-center emotion complaints + 2-turn calls + spoken tool-calling + 15% Stage 1 replay (1) teach empathetic call-center responses, multi-turn memory, and spoken tool calling, (2) recover VoiceBench IFEval from Stage 2a's `11.0%` regression, and (3) hold LibriSpeech WER `≤ 6%` and CREMA-D emotion `≥ 65–70%`?

**Dataset (`gpt-hear-callcenter-data:/callcenter_stage2b`):** `1,220` verified 16 kHz mono `.flac` clips (`197.8 min`; `218` ElevenLabs `eleven_v3` + `1,002` `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` on Modal L40S, speaker-disjoint train/test voices, scripts generated by `Qwen/Qwen3-4B` on Modal L40S): `600/60` paired angry/sad/calm complaints, `150/15` 2-turn calls (`300/30` clips), `200/30` spoken tool-calling requests (5 support APIs in Qwen3 `<tool_call>` format + 15% no-tool), plus `4,000` English text instruction-following examples from `HuggingFaceTB/smoltalk`. VoiceAssistant-400K filtered `516` `"I am a voice assistant"` refusals (`29,484` remaining; `10,000` sampled).

**Setup:** Base commit `92303f1` with [data/prepare_stage2b_callcenter.py](data/prepare_stage2b_callcenter.py) and [train/stage2b_callcenter.py](train/stage2b_callcenter.py). Trainable params: `36,191,232` (`16,515,072` LoRA `r=8` + `19,676,160` projector), `A100-SXM4-80GB`, `batch_size=8` × `grad_accum=2` (effective `16`), per-example loss, `/tmp` Whisper feature cache, seed `42`. Outputs on Modal volume `gpt-hear-stage2b-whisper-runs`.

### Run log

| Run | Status | Hardware | Setup | Outcome | Modal App |
| --- | --- | --- | --- | --- | --- |
| `d0ff69c99695` | Completed (smoke) | A100-80GB PCIe | 1-step verification (`--max-steps 1 --batch-size 2 --grad-accum 1`, 2 dev clips each) | Passed in 53s (`9.68 GiB` VRAM, `516` VA refusals filtered, `dev_wer=2.27%`, `dev_emotion=100%` [2/2]) | [ap-XoGDqEDUNpu35HWCIKhkUM](https://modal.com/apps/dxuanhuy2003/main/ap-XoGDqEDUNpu35HWCIKhkUM) |
| `83f009d81ad8` | **Completed** | A100-SXM4-80GB | 1 epoch (`1,310` steps, `20,950` examples: `2,400` paired + `750` multi-turn + `800` tools + `4,000` text IF + `10,000` filtered VA + `3,000` Stage 1 replay) | Finished in 1h53m (`24.19 GiB` VRAM, `12,894` cache hits / `15,286` misses). Best checkpoint (`83f009d81ad8/best`): `tool_acc=100%`, `cc_loss=0.6383`, `dev_wer=5.42%`, `dev_emotion=81.28%`. | [ap-72jlJUcAALhpFWiK9Rb0nP](https://modal.com/apps/dxuanhuy2003/main/ap-72jlJUcAALhpFWiK9Rb0nP) |
| `83f009d81ad8` (test) | **Completed** | A100-80GB | `--test-checkpoint 83f009d81ad8/best` on full `test-clean` + `crema_d/test` + `callcenter/test` + `tools` + `va/dev` | Finished in 28m39s: **`100%` tool acc (`30/30`)**, **`0.6383` CC loss**, **`5.42%` WER**, **`68.16%` CREMA-D test** (`68.39%` macro). | [ap-J82blWknvgUMB87Sv2Ry2M](https://modal.com/apps/dxuanhuy2003/main/ap-J82blWknvgUMB87Sv2Ry2M) |
| `83f009d81ad8` (bench) | **Completed** | A100-SXM4-80GB | `eval/run_whisper_benchmarks.py --checkpoint stage2b:83f009d81ad8/best --batch-size 16` | Finished in 10m27s: VoiceBench IFEval **`42/345 (12.17%)`**, Big Bench Audio **`7/200 (3.5%, 163 unrecognized)`**. | [ap-Vnk9RT3hHdWcpuXfmxCnJk](https://modal.com/apps/dxuanhuy2003/main/ap-Vnk9RT3hHdWcpuXfmxCnJk) |

### Held-out test evaluation vs. prior stages (`83f009d81ad8/best`)

| Benchmark (Split) | Stage 1 Whisper (`4929f70165eb`) | Stage 2a (`993f94b4d36e`) | **Stage 2b (`83f009d81ad8/best`)** | Target |
| --- | ---: | ---: | ---: | --- |
| **Spoken Tool-Calling** (`30` unseen-voice clips) | — | — | **100.0% (`30/30`) · 100.0% JSON (`25/25`)** (`loss 0.1416`) | High ✅ |
| **Call-Center Tone + Multi-Turn** (`60` paired + `15` 2-turn) | — | — | **0.6383 loss** (`paired 0.6481`, `multiturn 0.6284`) | Low ✅ |
| **LibriSpeech `test-clean`** (`2,620` clips / `52,576` words) | 4.09% WER | 4.41% WER | **5.42% WER** (`loss 0.1398`, S `2,274`/D `201`/I `375`) | ≤ 6% ✅ |
| **CREMA-D `test`** (`738` clips / `9` unseen actors) | 69.78% (`69.99%` macro) | 70.05% (`70.35%` macro) | **68.16%** (`68.39%` macro, `503/738`, `0` unknown, `loss 0.6653`) | ≥ 65–70% ✅ |
| **VoiceAssistant `dev`** (`500` clips) | — | 1.0261 loss (`36.02%` F1) | **1.1055 loss** (`29.12%` F1) | — |
| **VoiceBench IFEval** (`345`, strict rules) | — | 38/345 (11.01%) | **42/345 (12.17%)** | > 63% ❌ |
| **Big Bench Audio** (`200`, answer match) | — | 68/200 (34.00%) | **7/200 (3.50%, 163 unrecognized)** | ≥ 45% ❌ |

Per-class CREMA-D `test` accuracy (`83f009d81ad8/best`): `angry` **78.6%** (`126`), `neutral` **77.8%** (`108`), `disgust` **73.0%** (`126`), `happy` **73.0%** (`126`), `fear` **60.3%** (`126`), `sad` **47.6%** (`126`).

### Observations vs. interpretations & limitations

- **Observations:** Stage 2b achieved `100.0%` (`30/30`) exact spoken tool calling and `100.0%` (`25/25`) valid Qwen3 `<tool_call>` JSON on held-out unseen voices, cut call-center paired+multi-turn loss from `3.69 → 0.6383`, and passed both no-forgetting gates (`5.42%` LibriSpeech `test-clean` WER; `68.16%` CREMA-D `test` with `0.6653` loss — better calibrated than Stage 2a's `0.8206`). However, VoiceBench IFEval (`12.17%`) barely moved from Stage 2a (`11.01%`), and Big Bench Audio deterministic matching fell to `7/200` with `163` unrecognized outputs because replies were conversational sentences rather than bare choices/numbers.
- **Interpretations & limitations:** Stage 2b's audio bridge + LoRA strongly specialized for call-center empathy, multi-turn memory, and structured tool calling while preserving words (`5.42%` WER) and vocal emotion (`68.2%` CREMA-D). The persistent IFEval/BBA gap stems from two factors: (1) `eval/run_whisper_benchmarks.py` feeds bare `{audio}` without the `"Answer the question..."` wrapper used in training, and (2) LoRA trained on spoken conversational data still overrides strict benchmark formatting unless spoken instruction-following examples (audio + strict constraints) are included directly or Qwen stays frozen for general tasks.
- **Decision / next step:** Ready to test `stage2b:83f009d81ad8/best` live in `demo/whisper_agent.py` (with ElevenLabs + Therapy/Call-Center Orb) and proceed to **Stage 2c (Multilingual EN/ZH/VI)** or spoken-IFEval/delegation data as desired.

**Artifacts:** Checkpoints (`latest/`, `epoch-1/`, `best/`, each with `projector.safetensors`, `lora/`, `meta.json`) and `config.json` on Modal volume `gpt-hear-stage2b-whisper-runs` under `83f009d81ad8/`. Local snapshots: [config.json](eval/experiment-results/stage2b-whisper-83f009d81ad8/config.json) and `eval/results/stage2b-whisper-83f009d81ad8/`.

### Live interactive testing findings (`demo/whisper_agent.py` · 2026-12-19)

- **Observations (real laptop mic, Therapist Orb mode):**
  - **Transcription:** Accurate on live microphone speech.
  - **Emotion detection:** Poor calibration on natural, unexaggerated speech. Rarely predicts `neutral`; subtle sadness is missed unless exaggerated, and normal/subtle mic speech frequently defaults to `fear` or `disgust`.
  - **Emotion taxonomy:** The 6 CREMA-D labels (`angry, disgust, fear, happy, neutral, sad`) are too coarse for real call-center and conversational nuance.
  - **Emotion-conditioned response:** Even when the user speaks with clear emotion, the agent's reply pass does not noticeably adapt to or integrate the user's vocal emotion into its response.
- **Root-cause interpretations:**
  - **Studio-actor domain shift:** Emotion training relied on CREMA-D (over-acted studio clips where `neutral` is only 14.6% of clips) with no real-mic noise/reverb/gain augmentation, so quiet/natural laptop mic audio maps to `fear`/`disgust`.
  - **Tiny & narrow emotion-response supervision:** Paired tone-conditioned replies were only `600` synthetic clips (`~11.5%` of epoch after 4× upsampling) and strictly customer-support complaints, overwhelmed by `10,000` neutral VoiceAssistant-400K clips. Also, the demo's 2-pass architecture only uses Pass 1's emotion for the UI orb and never conditions Pass 2 on it, while Pass 2 was not trained with single-pass Chain-of-Emotion (`<emotion>...</emotion>` + reply).
- **Planned fixes:**
  1. **Expanded emotion taxonomy + realistic audio:** Design a richer conversational/call-center emotion set, source realistic non-acted audio (e.g., MSP-Podcast, IEMOCAP, MELD, real conversational recordings) labeled with frontier audio LLMs + human verification, and add mic-realistic audio augmentation (room reverb, background noise, bandpass/codec, gain jitter).
  2. **True emotion-integrated responses & benchmarking:** Scale up "same words, different tone" conversational training (including single-pass `<emotion>` reasoning before replying) and evaluate on emotion-aware spoken dialogue benchmarks (**SD-Eval**, **StyleTalk**, **AIR-Bench Chat**, plus a human-verified paired test set).





