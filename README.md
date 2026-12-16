# gpt-hear

An experiment to teach Qwen3-4B to accept audio input and respond based on what it hears. We use Modal for GPU compute.

| Directory | Purpose |
| --- | --- |
| [`data/`](data/) | Audio dataset preparation and preprocessing |
| [`train/`](train/) | Training code and Modal GPU jobs |
| [`checkpoint/`](checkpoint/) | Downloaded model checkpoints |
| [`inference/`](inference/) | Model loading and response generation from audio |
| [`demo/`](demo/) | User interface for submitting audio and getting a response |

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

From the repository root, start the demo with the full Stage 1 checkpoint.

```sh
modal run -m demo.app --checkpoint 1125ba8ef374/epoch-1.safetensors
```

Open the local URL printed in the terminal. The demo defaults to port 8765 and picks a free port if it is busy. Click the microphone to start recording, then click again to submit, or choose an audio file. **Transcribe** shows the Stage 1 transcript. **Conversation** passes that transcript and the recent conversation to Qwen3-4B for a text answer. Both modes accept clips up to 60 seconds.

The page runs locally and sends clips to the Modal GPU for inference. The demo starts warming the model when you launch it. Stop the terminal command when you’re done.

## Stage 2 spoken Q&A on Modal

Prepare the dataset and start training from the full Stage 1 projector checkpoint.

```sh
modal run -m train.stage2::prepare
modal run -m train.stage2::train
```

Preparation reads the required columns from VoiceAssistant-400K on a Modal CPU worker and stores 30,000 train and 500 dev examples in `gpt-hear-stage2-data`. The manifests contain question transcripts for inspection, answer text, and paths to 16 kHz mono FLAC clips. Preparation keeps first-turn questions, deduplicates normalized prompts, and excludes prompt matches from both evaluation benchmarks. Questions must be at most 20 seconds and answers at most 192 tokens including end of turn.

Training defaults to one pass on an H100 with batch size 16. FastConformer and Qwen stay frozen. Only the projector learns from cross-entropy on the answer and end-of-turn tokens. The trainer logs batch and running training loss. It saves projectors after 5,000, 15,000, and 30,000 examples in `gpt-hear-stage2-runs`, with dev loss and generated answers for a fixed sample. The dev token F1 measures word overlap with the reference. Use the lowest dev loss to select a checkpoint for the held-out [evaluation](plan.md).
