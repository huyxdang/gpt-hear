"""Evaluate Stage 2a Whisper-large-v3 + 4x MLP + Qwen3-4B (merged LoRA) on expanded benchmarks."""

from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random

import modal

from eval.benchmark_inference import (
    ANSWER_LIMITS,
    BBA_SUFFIX,
    EXPANDED_BENCHMARKS,
    SETS,
    SYSTEM_PROMPTS,
    evaluate_benchmark,
    read_examples,
)
from train.stage1 import AUDIO_SLOT
from train.stage2_whisper import (
    DECODER,
    DOWNSAMPLE_FACTOR,
    ENCODER,
    RUNS_VOLUME_NAME,
    SAMPLE_RATE,
    build_projector,
    training_image,
)


ROOT = Path(__file__).resolve().parents[1]
LOCAL_EXPANDED = ROOT / "data/eval_sets_expanded"
SEED = 42

app = modal.App("gpt-hear-eval-whisper-benchmarks")
VOLUMES = {
    "/models": modal.Volume.from_name("gpt-hear-model-cache"),
    "/stage2": modal.Volume.from_name(RUNS_VOLUME_NAME),
    "/stage2b": modal.Volume.from_name("gpt-hear-stage2b-whisper-runs"),
}
image = (
    training_image.env({
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONHASHSEED": str(SEED),
        "HF_HUB_OFFLINE": "1",
    })
    .add_local_python_source("train", "eval")
    .add_local_dir(LOCAL_EXPANDED, str(SETS))
)


class WhisperBenchmarkModel:
    """Whisper-large-v3 + 4x MLP + Qwen3-4B (merged LoRA) for batched benchmark generation."""

    def __init__(self, checkpoint_dir: Path):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            WhisperFeatureExtractor,
            WhisperModel,
        )

        self.torch = torch
        self.device = torch.device("cuda")

        projector_path = checkpoint_dir / "projector.safetensors"
        lora_dir = checkpoint_dir / "lora"
        if not projector_path.is_file():
            raise FileNotFoundError(f"Missing projector weights: {projector_path}")

        downsample_factor = DOWNSAMPLE_FACTOR
        with safe_open(str(projector_path), framework="pt") as handle:
            meta = handle.metadata() or {}
            if "downsample_factor" in meta:
                downsample_factor = int(meta["downsample_factor"])
        self.downsample_factor = downsample_factor
        self.projector_sha256 = sha256(projector_path.read_bytes()).hexdigest()

        whisper = WhisperModel.from_pretrained(ENCODER, torch_dtype=torch.bfloat16)
        self.encoder = whisper.encoder.to(self.device).eval().requires_grad_(False)
        self.encoder_dim = whisper.config.d_model
        del whisper

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(ENCODER)
        # Whisper mel hop is 160 samples (100 Hz) and encoder conv2 has stride 2 -> 320 samples/frame (50 Hz).
        self.samples_per_encoder_frame = self.feature_extractor.hop_length * 2

        base_decoder = AutoModelForCausalLM.from_pretrained(
            DECODER,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device)

        if lora_dir.is_dir() and (lora_dir / "adapter_config.json").is_file():
            from peft import PeftModel

            peft_model = PeftModel.from_pretrained(base_decoder, str(lora_dir), is_trainable=False)
            self.decoder = peft_model.merge_and_unload()
            self.lora_merged = True
        else:
            self.decoder = base_decoder
            self.lora_merged = False

        self.decoder.eval().requires_grad_(False)
        self.decoder.config.use_cache = True
        self.decoder_dim = self.decoder.config.hidden_size

        self.tokenizer = AutoTokenizer.from_pretrained(DECODER)
        self.tokenizer.padding_side = "left"
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad = self.tokenizer.pad_token_id

        self.projector = build_projector(
            encoder_dim=self.encoder_dim,
            decoder_dim=self.decoder_dim,
            downsample_factor=self.downsample_factor,
        ).to(self.device)
        self.projector.load_state_dict(load_file(str(projector_path), device=str(self.device)))
        self.projector.eval().requires_grad_(False)

    def _tokens(self, text: str):
        return self.torch.tensor(
            self.tokenizer.encode(text, add_special_tokens=False),
            device=self.device,
            dtype=self.torch.long,
        )

    def _embed(self, ids):
        return self.decoder.get_input_embeddings()(ids)

    def audio_frames(self, examples):
        import soundfile

        torch = self.torch
        max_samples = self.feature_extractor.n_samples
        max_encoder_frames = self.encoder.config.max_source_positions

        chunk_waveforms = []
        chunk_frame_counts = []
        chunks_per_example = []

        for item in examples:
            audio_path = Path(item[0]) if isinstance(item, tuple) else Path(item)
            waveform, rate = soundfile.read(audio_path, dtype="float32")
            if rate != SAMPLE_RATE or waveform.ndim != 1:
                raise ValueError(
                    f"Expected mono {SAMPLE_RATE} Hz audio: {audio_path} (got rate={rate}, ndim={waveform.ndim})"
                )
            # Chunk >30s clips into 30s Whisper windows so long Big Bench Audio questions are never truncated.
            num_chunks = max(1, ceil(len(waveform) / max_samples))
            chunks_per_example.append(num_chunks)
            for idx in range(num_chunks):
                chunk = waveform[idx * max_samples:(idx + 1) * max_samples]
                enc_frames = max(
                    1,
                    min(ceil(len(chunk) / self.samples_per_encoder_frame), max_encoder_frames),
                )
                chunk_waveforms.append(chunk)
                chunk_frame_counts.append(enc_frames)

        features = self.feature_extractor(
            chunk_waveforms,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        ).input_features.to(device=self.device, dtype=self.encoder.dtype)

        with torch.inference_mode():
            encoded = self.encoder(input_features=features).last_hidden_state
            trimmed_examples = []
            offset = 0
            for num_chunks in chunks_per_example:
                parts = [
                    encoded[offset + i, :chunk_frame_counts[offset + i]].float()
                    for i in range(num_chunks)
                ]
                offset += num_chunks
                trimmed_examples.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))

            projected = self.projector.downsample_and_project(trimmed_examples)
            target_dtype = self.decoder.dtype
            return [frames.to(target_dtype) for frames in projected]

    def audio_chat_prefix(self, messages, audio_frames):
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        chunks = prompt.split(AUDIO_SLOT)
        if len(chunks) != len(audio_frames) + 1:
            raise ValueError("Each spoken chat turn needs exactly one audio input.")
        prefix = []
        with self.torch.inference_mode():
            chunk_embeds = [self._embed(self._tokens(text)) for text in chunks]
        for text_embed, frames in zip(chunk_embeds[:-1], audio_frames, strict=True):
            prefix.extend((text_embed, frames))
        prefix.append(chunk_embeds[-1])
        return self.torch.cat(prefix, dim=0)

    def generate_from_prefixes(self, prefixes, max_new_tokens: int) -> list[str]:
        torch = self.torch
        max_length = max(map(len, prefixes))
        padded = torch.stack([
            torch.nn.functional.pad(prefix, (0, 0, max_length - len(prefix), 0))
            for prefix in prefixes
        ])
        lengths = torch.tensor([len(prefix) for prefix in prefixes], device=self.device)
        attention = torch.arange(max_length, device=self.device)[None, :] >= (max_length - lengths[:, None])
        generated = self.decoder.generate(
            inputs_embeds=padded,
            attention_mask=attention,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.eos,
            pad_token_id=self.pad,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)


@app.function(image=image, gpu="A100-80GB", max_containers=1, cpu=4, memory=32768, timeout=7200, volumes=VOLUMES)
def evaluate(checkpoint: str, benchmarks: list[str], batch_size: int):
    import numpy as np
    import torch
    from huggingface_hub import try_to_load_from_cache

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    if checkpoint.startswith("stage2b:"):
        checkpoint_dir = Path("/stage2b") / checkpoint[len("stage2b:"):]
        volume_name = "gpt-hear-stage2b-whisper-runs"
    else:
        checkpoint_dir = Path("/stage2") / checkpoint
        volume_name = RUNS_VOLUME_NAME
    decoder_config = Path(try_to_load_from_cache(DECODER, "config.json"))
    encoder_config = Path(try_to_load_from_cache(ENCODER, "config.json"))

    model = WhisperBenchmarkModel(checkpoint_dir)
    print(
        f"[loaded] checkpoint={checkpoint} lora_merged={model.lora_merged} "
        f"downsample={model.downsample_factor} gpu={torch.cuda.get_device_name()}",
        flush=True,
    )

    yield "run_config", {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "decoder": DECODER,
        "decoder_revision": decoder_config.parent.name,
        "encoder": ENCODER,
        "encoder_revision": encoder_config.parent.name,
        "checkpoint": checkpoint,
        "checkpoint_volume": volume_name,
        "projector_sha256": model.projector_sha256,
        "lora_merged": model.lora_merged,
        "downsample_factor": model.downsample_factor,
        "batch_size": batch_size,
        "seed": SEED,
        "speech_input": "projected_audio_embeddings",
        "audio_chunking": "30s_windows_concat",
        "include_text": False,
        "answer_max_new_tokens": {name: ANSWER_LIMITS[name] for name in benchmarks},
        "system_prompts": {name: SYSTEM_PROMPTS[name] for name in benchmarks},
        "benchmarks": {name: EXPANDED_BENCHMARKS[name] for name in benchmarks},
        "think": False,
        "do_sample": False,
        "big_bench_audio_suffix": BBA_SUFFIX.strip() if "big_bench_audio" in benchmarks else None,
        "manifest_sha256": {
            name: sha256((SETS / f"{name}.jsonl").read_bytes()).hexdigest() for name in benchmarks
        },
    }

    for benchmark in benchmarks:
        print(f"[condition] {benchmark} stage2a-whisper speech-only", flush=True)
        rows = evaluate_benchmark(
            model,
            benchmark,
            batch_size,
            sets=SETS,
            include_text=False,
            counts=EXPANDED_BENCHMARKS,
        )
        yield benchmark, rows


def save_result(output: Path, name: str, rows):
    if name == "run_config":
        (output / "run_config.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"[saved] run_config.json", flush=True)
        return
    with (output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[saved] {name}.jsonl rows={len(rows)}", flush=True)


@app.local_entrypoint()
def main(
    checkpoint: str = "993f94b4d36e/best",
    batch_size: int = 16,
    output_dir: str = "",
    benchmark: str = "",
):
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if benchmark and benchmark not in EXPANDED_BENCHMARKS:
        raise ValueError(f"Choose a benchmark from {', '.join(EXPANDED_BENCHMARKS)}.")
    benchmarks = [benchmark] if benchmark else list(EXPANDED_BENCHMARKS)
    for name in benchmarks:
        read_examples(LOCAL_EXPANDED, name, EXPANDED_BENCHMARKS)

    raw_ckpt = checkpoint[len("stage2b:"):] if checkpoint.startswith("stage2b:") else checkpoint
    stage_prefix = "stage2b-whisper" if checkpoint.startswith("stage2b:") else "stage2a-whisper"
    run_id = Path(raw_ckpt).parts[0]
    output = Path(output_dir) if output_dir else ROOT / "eval/results" / f"{stage_prefix}-{run_id}"
    output.mkdir(parents=True, exist_ok=True)
    print(f"Writing speech-only responses to {output.resolve()}", flush=True)

    for name, rows in evaluate.remote_gen(checkpoint, benchmarks, batch_size):
        save_result(output, name, rows)
