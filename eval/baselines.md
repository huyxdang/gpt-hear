# Stage 1 speech and Qwen text baselines

## Direct audio benchmark

The current runner inserts the recording’s projected audio embeddings into the user message and generates the answer in one Qwen pass. The text baseline uses the paired written question. Both conditions use the same answer prompt and decoding settings.

```sh
modal run -m eval.run_baselines --batch-size 24
```

Use the scoring commands below with the output directory printed by the runner. The direct audio run used the same checkpoint, prompts, answer token limits, batch size, and seed listed below. Big Bench Audio scoring accepts explicit numbered choices such as `1. Yes`. I checked that this rule produces the same scores on the archived run.

| Benchmark | Direct Stage 1 audio | Qwen text | Audio minus text |
| --- | ---: | ---: | ---: |
| VoiceBench IFEval, strict prompts | 14/100 (14%) | 82/100 (82%) | −68 pp |
| Big Bench Audio, normalized answers | 4/40 (10%) | 22/40 (55%) | −45 pp |

All four correct direct-audio Big Bench Audio answers were in Navigation. The scorer could not recognize a final answer in 24 audio responses and one text response. The text responses exactly matched the archived run on all 140 prompts. Raw responses and scorer output are in `eval/results/direct-audio-stage1/`. [Modal run](https://modal.com/apps/dxuanhuy2003/main/ap-hXNUaLFWF0WFJ8Bz1y8eoU)

## Recorded transcript-based benchmark

In the recorded speech condition, the Stage 1 projector and Qwen generate a transcript. The transcript becomes the user message for a second Qwen pass. The text condition sends the paired benchmark prompt straight to the same frozen Qwen decoder. Each prompt starts a fresh conversation and gets one response per condition.

## Inputs and model

| Setting | Value |
| --- | --- |
| VoiceBench IFEval | 100 prompts, representative sample with seed 42, dataset revision `b02edcef1330480be3a11bd6f7434ac32f05ad08` |
| Big Bench Audio | 40 prompts, 10 per category from the fixed Hugging Face vibe subset, dataset revision `af7bb9c25b015792583ca4da3ee27ec62cb79fe6` |
| Audio | Prepared mono 16 kHz PCM16 WAVs with the original question audio |
| Text | Paired `prompt` from the same prepared manifest |
| Decoder | `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`, bfloat16 with SDPA |
| Audio encoder | `nvidia/stt_en_fastconformer_hybrid_large_pc` at `e60371c84e0d84d12d3ce5c94732022c8388b7ea`, dithering disabled |
| Projector | `1125ba8ef374/epoch-1.safetensors` from `gpt-hear-stage1-runs`, SHA-256 `063c89b5a8d58265c767daf5aa14cc77fe2a0876caafbfef3e3de7f65ecbace1` |
| ASR prompt | `Transcribe this audio. Output only the transcript.` |

The run saves resolved model revisions, the projector SHA-256, both manifest SHA-256 values, and runtime settings to `run_config.json` alongside the predictions.

| Benchmark | Manifest SHA-256 | Audio inventory SHA-256 |
| --- | --- | --- |
| VoiceBench IFEval | `6ee12f2b0e1a3a5aa84797a48fbdfd36e1c331a7fdc0b5e564ee62598108b207` | `022278c614887843c013f927fe7abd721fbbafa4fcadad6e8ea36eae180a6d53` |
| Big Bench Audio | `d7aa977de5abc7334517a532a60db48f795b938e9aee0b96542ccc7d99accd49` | `3dfb1c6234808d748fa9b8df7b5cc7b4d125a718e6309c42b8cf2cb371b0c782` |

Each audio inventory hashes one `relative_path sha256` line per recording, in manifest order, using UTF-8 and LF line endings.

## Execution

- One H100 with 80 GB, one Modal container, 4 CPUs, 16 GiB host RAM, and one-hour timeout. One model load serves both conditions and both benchmarks.
- Batch size 24. Each benchmark is sorted by audio duration with ID as a tie-breaker. The saved rows are restored to manifest order. Big Bench Audio runs first.
- Greedy decoding with one completion, no thinking, left padding, and `<|im_end|>` as the generation stop token. Maximum new tokens are 768 for transcription, 1,024 for IFEval answers, and 768 for Big Bench Audio answers. An empty transcript produces an empty speech answer.
- PyTorch 2.7.1 with CUDA 12.6, Transformers 4.51.3, and NeMo 2.4.0 on Python 3.11. Seed 42 for Python, NumPy, and PyTorch. PyTorch deterministic algorithms are enabled, cuBLAS workspace is `:4096:8`, cuDNN benchmarking and TF32 matmul are disabled, and Hugging Face loads from the existing offline cache.

Both input conditions use the same answer system prompt within each benchmark.

> **VoiceBench IFEval** — You are a helpful assistant. Follow the user's instructions, including their formatting and length requirements.
>
> **Big Bench Audio** — Answer the user's question. Return only the final answer using the options when provided.

For Big Bench Audio, the runner appends `Give only the final answer as a single choice or number.` to both user messages, after the transcript in the speech condition. The initial 96-token diagnostic cut off some explanations before the final answer. The reported Big Bench Audio scores use the rerun with the larger budget and this instruction.

## Scoring

- **VoiceBench IFEval** uses the official strict prompt pass rate at scorer revision `b56154172f2a57a43d29005de7d0471d748d70d1`. A prompt passes when the response passes all its instruction checks. Python and `langdetect` are seeded with 42 for each condition. The NLTK `punkt_tab.zip` used for scoring has SHA-256 `e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106`.
- **Big Bench Audio** reports normalized answer accuracy, overall and by category. It compares extracted final choices and numeric answers to the published keys. For Web of Lies, an explicit assertion about the named person can also resolve a yes/no answer. Unrecognized outputs count as incorrect. This run uses deterministic answer matching. The [public leaderboard methodology](https://huggingface.co/blog/big-bench-audio-release) uses a Claude judge.

## Score responses

The transcript-based inference runner used for the recorded results is available at commit `750d600`.

```sh
python -m pip install absl-py==2.3.1 immutabledict==4.2.1 langdetect==1.0.9 loguru==0.7.3 nltk==3.9.1 numpy==1.26.4
python -m nltk.downloader punkt_tab
python eval/score_baselines.py eval/results/<run-timestamp>
```

The output directory contains paired responses and scoring artifacts. The historical run also contains generated transcripts.

### Regrade Big Bench Audio with OpenAI

Install the optional judge dependencies and copy `.env.example` to `.env` if you have yet to create it. Add your OpenAI API key to the local `.env`. [Create an API key](https://platform.openai.com/api-keys)

```sh
python -m pip install openai python-dotenv
python -m eval.judge_big_bench eval/results/direct-audio-stage1
```

The judge sends the original question, official answer, and one saved reply per request. It uses GPT-6 Luna with reasoning effort set to `none` and applies the same rubric to both modalities. The defaults make up to 80 API calls per 40-question run. Pass more run directories to regrade additional saved runs. [Model settings](https://developers.openai.com/api/docs/models/gpt-6-luna) · [Big Bench Audio rubric](https://huggingface.co/blog/big-bench-audio-release)

The script saves per-reply judgments, overall and category scores, and deterministic score counts in `big_bench_audio_openai_judgments.json`. Rerunning the same command resumes from the saved verdicts. The original outputs and scores remain in their existing files. The leaderboard uses a different judge model, so report the Luna scores with their judge name.

On the saved direct-audio run, GPT-6 Luna scored **4/40 (10%)** for Stage 1 direct audio and **22/40 (55%)** for Qwen text input. Luna and the deterministic scorer agreed on all 80 individual replies. The scored replies came from the existing inference run, so the comparison isolates the change in grader.

## Results

| Benchmark | Stage 1 speech → transcript → Qwen | Qwen text input | Speech minus text |
| --- | ---: | ---: | ---: |
| VoiceBench IFEval, strict prompts | 63/100 (63.0%) | 82/100 (82.0%) | −19.0 pp |
| Big Bench Audio, normalized answers | 17/40 (42.5%) | 22/40 (55.0%) | −12.5 pp |

| Big Bench Audio category | Speech | Text |
| --- | ---: | ---: |
| Formal fallacies | 5/10 | 5/10 |
| Navigation | 6/10 | 5/10 |
| Object counting | 4/10 | 5/10 |
| Web of Lies | 2/10 | 7/10 |

There were 8 unrecognized Big Bench Audio speech answers and 1 unrecognized text answer. The speech transcripts matched exactly across both Big Bench Audio passes on all 40 recordings. The stored predictions are in `eval/results/20261215T173956975065Z/`. Both jobs completed and released their GPU. [VoiceBench run](https://modal.com/apps/dxuanhuy2003/main/ap-QADZxMXEjtG8liZtqyZIUL) · [Corrected Big Bench Audio run](https://modal.com/apps/dxuanhuy2003/main/ap-3VGXtSFsCAAM68mJO2Vv7U)

## Expanded evaluation with GPT-6 Luna · 2026-12-17

Run `eval/results/expanded-ced277dcb34f/`. We rescored the same 1,635 saved replies across 545 prompts. No new generation. Each cell shows passes / prompts and pass rate.

| Benchmark | Grader | Stage 1 direct audio | Stage 2 direct audio | Qwen typed |
| --- | --- | ---: | ---: | ---: |
| VoiceBench IFEval | Luna | 1/345 (0.3%) | 72/345 (20.9%) | 155/345 (44.9%) |
| VoiceBench IFEval | Strict rules | 44/345 (12.8%) | 145/345 (42.0%) | 267/345 (77.4%) |
| Big Bench Audio | Luna | 22/200 (11.0%) | 61/200 (30.5%) | 116/200 (58.0%) |
| Big Bench Audio | Answer match | 16/200 (8.0%) | 60/200 (30.0%) | 110/200 (55.0%) |

**Stage 2 improved over Stage 1 under both graders on both benchmarks.** Treat the VoiceBench Luna scores as provisional. IFEval checks explicit constraints. Our custom Luna rubric also asks whether the reply completes the task. Luna saw the written request and reply, without the audio or rule results. For Big Bench Audio it also saw the official answer and could accept equivalent wording. We used `gpt-6-luna` with reasoning effort `none`.

### Where the graders disagree

Counts below follow the model order above.

| Benchmark | Grader disagreement | Stage 1 | Stage 2 | Qwen typed |
| --- | --- | ---: | ---: | ---: |
| VoiceBench IFEval | Rules passed, Luna failed | 43 | 80 | 123 |
| VoiceBench IFEval | Rules failed, Luna passed | 0 | 7 | 11 |
| Big Bench Audio | Answer match passed, Luna failed | 0 | 0 | 0 |
| Big Bench Audio | Answer match failed, Luna passed | 6 | 1 | 6 |

Big Bench Audio graders agreed on 587/600 replies. Short answers such as counts and yes/no decisions may help explain the agreement. On VoiceBench they agreed on 771/1,035. The gap also appears on typed input, so audio quality alone cannot explain it.

VoiceBench #1075 illustrates a rules-only pass. Stage 1 repeated the diaper ad request inside quotes. A quoted string can be valid JSON even though the reply contains no ad. Luna rejected it. Stage 1’s sole Luna pass was #1092, a short post about Japan.

**Next check** — Manually review examples from both disagreement directions, especially typed Qwen and Stage 2. Check task completion and exact constraints separately, including word counts and formatting. Neither grader establishes ground truth on its own.

### Luna passes by category

Each entry counts whole replies that passed. VoiceBench categories overlap, so each prompt counts once in the overall score even if it appears in several rows.

| Benchmark | Category | Stage 1 direct audio | Stage 2 direct audio | Qwen typed |
| --- | --- | ---: | ---: | ---: |
| VoiceBench IFEval | Change Case | 0/66 | 20/66 | 37/66 |
| VoiceBench IFEval | Combination | 0/20 | 0/20 | 9/20 |
| VoiceBench IFEval | Detectable Content | 0/23 | 3/23 | 15/23 |
| VoiceBench IFEval | Detectable Format | 0/88 | 12/88 | 50/88 |
| VoiceBench IFEval | Keywords | 0/106 | 22/106 | 36/106 |
| VoiceBench IFEval | Length Constraints | 1/90 | 13/90 | 28/90 |
| VoiceBench IFEval | Punctuation | 0/33 | 2/33 | 8/33 |
| VoiceBench IFEval | Startend | 0/45 | 17/45 | 21/45 |
| Big Bench Audio | Formal Fallacies | 3/50 | 25/50 | 28/50 |
| Big Bench Audio | Navigate | 18/50 | 24/50 | 24/50 |
| Big Bench Audio | Object Counting | 1/50 | 12/50 | 24/50 |
| Big Bench Audio | Web Of Lies | 0/50 | 0/50 | 40/50 |

[Open the Luna explorer](benchmark-explorer.html) locally to inspect replies and verdicts. Playback requires the recordings under `data/eval_sets_expanded/`. The local Benchmark Explorer workspace contains the grading script `judge_saved_replies.py`, per-reply judgments in `luna-verdicts.jsonl`, and `benchmark-explorer.html`.

[Compare the 5K, 15K and 30K Stage 2 checkpoints](../EXPERIMENTS.md) on these same prompts.
