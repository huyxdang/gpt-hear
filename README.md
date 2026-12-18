# gpt-hear

An experiment to teach Qwen3-4B to accept audio input and respond based on what it hears. We use Modal for GPU compute.

| Directory | Purpose |
| --- | --- |
| [`data/`](data/) | Audio dataset preparation and preprocessing |
| [`train/`](train/) | Training code and Modal GPU jobs |
| [`checkpoint/`](checkpoint/) | Downloaded model checkpoints |
| [`inference/`](inference/) | Model loading and response generation from audio |
| [`demo/`](demo/) | User interface for submitting audio and getting a response |
| [`eval/`](eval/) | Benchmark runner, scoring code, and recorded baseline results |

## Set up a fresh clone

From the repo root, create a Python 3.11 environment and sign in to the Modal workspace you plan to use. The Modal images install the training and inference dependencies in the cloud. [Modal setup guide](https://modal.com/docs/guide/getting-started)

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install modal
modal setup
```

A clone includes the demo UI and source code. Get the datasets, weights, and generated outputs separately as needed.

| Resource outside Git | How to get it |
| --- | --- |
| LibriSpeech `train-clean-100`, `dev-clean`, and `test-clean` | Run `modal run train/stage1.py::prepare` for cloud training. For local audio, install `aria2` and run [`download_librispeech.sh`](data/download_librispeech.sh). |
| FastConformer and Qwen3-4B weights | The first Stage 1 training run downloads them to `gpt-hear-model-cache` in your Modal workspace. |
| Trained audio projector (`.safetensors`) | Use the original checkpoint if you have access to its Modal workspace, or train your own with the [Stage 1 commands](#stage-1-training-on-modal). Use `modal volume get` as shown below to make a local copy. |
| VoiceAssistant-400K training subset | Run `modal run -m train.stage2::prepare` to assemble the subset on Modal. |
| VoiceBench IFEval and Big Bench Audio clips and manifests | Install the local benchmark dependencies and run the [benchmark preparation commands](#benchmark-data-and-results). |
| Raw evaluation outputs | Rerun the benchmarks to generate `eval/results/`. The [baseline report](eval/baselines.md) includes the recorded scores and run configuration. |

## Stage 1 speech-to-text data

We use LibriSpeech `train-clean-100` for training, `dev-clean` for validation, and `test-clean` for final evaluation. The three archives total about 7 GB. [OpenSLR LibriSpeech](https://www.openslr.org/12/)

With `aria2` installed, run this from the repository root.

```sh
./data/download_librispeech.sh
```

The script downloads the archives in parallel from OpenSLR's EU mirrors and verifies their checksums. Rerun the same command to resume an interrupted download. The default destination is `data/librispeech/`. Pass a directory as the first argument to save the archives elsewhere.

## Stage 1 training on Modal

Stage 1 freezes FastConformer-Large and Qwen3-4B and trains a linear audio projector. Qwen receives the projected audio and a transcription instruction. The loss scores only the reference transcript and its end-of-turn token.

With the Modal CLI authenticated, prepare the dataset on a CPU container and verify the pipeline with a one-step GPU run.

```sh
modal run train/stage1.py::prepare
modal run train/stage1.py::train --max-steps 1 --batch-size 1 --dev-examples 2
```

The prepare command downloads the three archives directly into a Modal Volume. The first train run downloads both pretrained models into a separate cache Volume. Training defaults to one H100 and batch size 16. The smoke command overrides the batch size and writes its own projector checkpoint.

Run one epoch over `train-clean-100` and validate on a fixed random sample of `dev-clean`. Set `--dev-examples 2703` to use the full validation split.

```sh
modal run train/stage1.py::train --epochs 1
```

Modal streams `[train]` lines every 25 steps and at the start and end of each epoch. They show batch loss, average training loss, step and clip counts, learning rate, gradient norm, clips per second, peak GPU memory, and estimated training time remaining in the epoch. `[dev]` lines report loss, WER, and counts of substituted, missing, and extra words every 250 steps and at the end of each epoch. Change the interval with `--eval-every`, or use `--eval-every 0` for epoch-end validation only. The Modal app link printed at launch also shows live logs and resource usage.

The following short runs process 256 training clips each and print training throughput and peak reserved GPU memory before dev evaluation.

```sh
GPT_HEAR_GPU='H100!' modal run train/stage1.py::train --batch-size 8 --max-steps 32 --dev-examples 2
GPT_HEAR_GPU='H100!' modal run train/stage1.py::train --batch-size 16 --max-steps 16 --dev-examples 2
```

The job saves the projector after each epoch to `gpt-hear-stage1-runs` and prints the saved checkpoint with the lowest dev word error rate (WER). Use that relative checkpoint path for final evaluation on `test-clean` and for retrieving the weights. `[test]` lines show progress, then report loss, WER, and word error counts across the full test split.

```sh
modal run train/stage1.py::train --test-checkpoint RUN_ID/epoch-1.safetensors
modal volume get gpt-hear-stage1-runs RUN_ID/epoch-1.safetensors checkpoint/RUN_ID-epoch-1.safetensors
```

## Microphone demo

From the repository root, start the demo with a Stage 1 checkpoint in your active Modal workspace. This example uses the original run. If you trained your own projector, substitute the relative checkpoint path printed by your run.

```sh
modal run -m demo.app --checkpoint 1125ba8ef374/epoch-1.safetensors
```

Open the local URL printed in the terminal. The demo defaults to port 8765 and picks a free port if it is busy. Click the microphone to start recording, then click again to submit, or choose an audio file. **Transcribe** shows the Stage 1 transcript. **Conversation** puts the projected audio embeddings in Qwen3-4B’s user message and generates a text reply in one pass. It can include up to six previous spoken turns and their replies. Both modes accept clips up to 60 seconds. The current Stage 1 projector was trained for transcription.

The page runs locally and sends clips to the Modal GPU for inference. The demo starts warming the model when you launch it. Stop the terminal command when you’re done.

## Stage 2 spoken Q&A on Modal

Prepare the dataset and train from a Stage 1 projector. Use the relative checkpoint path printed by your Stage 1 run. The original workspace can use `1125ba8ef374/epoch-1.safetensors`.

```sh
modal run -m train.stage2::prepare
modal run -m train.stage2::train --checkpoint RUN_ID/epoch-1.safetensors
```

Preparation reads the required columns from VoiceAssistant-400K on a Modal CPU worker and stores 30,000 train and 500 dev examples in `gpt-hear-stage2-data`. The manifests contain question transcripts for inspection, answer text, and paths to 16 kHz mono FLAC clips. Preparation keeps first-turn questions, deduplicates normalized prompts, and excludes prompt matches from both evaluation benchmarks. Questions must be at most 20 seconds and answers at most 192 tokens including end of turn.

Training defaults to one pass on an H100 with batch size 16. FastConformer and Qwen stay frozen. Only the projector learns from cross-entropy on the answer and end-of-turn tokens. The trainer logs batch and running training loss. It saves projectors after 5,000, 15,000, and 30,000 examples in `gpt-hear-stage2-runs`, with dev loss and generated answers for a fixed sample. The dev token F1 measures word overlap with the reference. Use the lowest dev loss to select a checkpoint for the held-out [evaluation](plan.md).

By default, Stage 2 reloads the checkpoint with the lowest dev loss and generates answers for both speech benchmarks on the training GPU. The Modal volume keeps the benchmark inputs' configuration and the replies under `RUN_ID/benchmarks/`. The local command scores the replies and saves the results under `eval/results/stage2-RUN_ID/`. Prepare [the benchmark clips](#benchmark-data-and-results) and install the scoring dependencies before running training with automatic evaluation.

```sh
python -m pip install absl-py immutabledict langdetect loguru nltk numpy openai python-dotenv
python -m nltk.downloader punkt_tab
```

VoiceBench uses the official strict scorer. Big Bench Audio always reports deterministic answer matching and also runs the [OpenAI judge](eval/baselines.md#regrade-big-bench-audio-with-openai) when `OPENAI_API_KEY` is configured. Use `--no-benchmark-eval` for training-only or smoke runs, or `--no-judge-big-bench` to use answer matching alone. Keep the local command connected for scoring. If it disconnects after benchmark generation, download `RUN_ID/benchmarks` from `gpt-hear-stage2-runs` and run the scorers with `--speech-only`.

### Browse VoiceAssistant-400K

Create or export a small preview and open the local browser to play the spoken questions and read the reference answers. The browser can also open an exported full subset.

```sh
modal run -m train.stage2::prepare --train-examples 32 --dev-examples 8
mkdir -p data/voiceassistant
modal volume get gpt-hear-stage2-data voiceassistant-v1-train32-dev8-seed42 data/voiceassistant/
python -m demo.dataset_browser --dataset data/voiceassistant/voiceassistant-v1-train32-dev8-seed42
```

Open `http://127.0.0.1:8767`. The browser reads local files and runs without a model or GPU.

## Benchmark data and results

Install `ffmpeg` with your system package manager, then run these commands locally from the repo root. The script recreates the 140 benchmark clips and their manifests in `data/eval_sets/`.

```sh
python -m pip install numpy pyarrow
python data/prepare_stage2_eval.py
```

The benchmark runner compares direct audio embeddings with the paired text prompts using the original projector and exact cached model revisions. Use the Modal workspace and environment with the original `gpt-hear-stage1-runs` and `gpt-hear-model-cache` volumes. The [baseline report](eval/baselines.md) has the inference and scoring commands and records the earlier transcript-based experiment.
