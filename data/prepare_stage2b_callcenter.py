"""Generate the Stage 2b English Call-Center dataset (zero-OpenAI pipeline).

Pipeline:
  1. Text scripts via cached ``Qwen/Qwen3-4B`` on Modal (``L40S``, ``bfloat16``,
     ``enable_thinking=False``, batched generation ``batch_size=16`` with strict
     JSON parsing & retries):
       - Paired Emotion Complaints: 220 scenarios (200 train + 20 test) -> 660 clips
       - Multi-Turn Dialogues:      165 dialogues (150 train + 15 test) -> 330 clips
       - Spoken Tool-Calling:       230 requests  (200 train + 30 test) -> 230 clips
  2. Expressive audio via ElevenLabs ``eleven_v3`` (1,220 clips total, ``max_workers=2``):
       - Inline emotion tags: ``[angry]``, ``[sad]``, ``[fearful]``, ``[calm]``
       - ``output_format=mp3_44100_128`` converted to 16 kHz mono ``.flac`` via ``ffmpeg``
       - Speaker-disjoint premade voices (7 train / 2 held-out test)
  3. Text-Only Instruction-Following Replay:
       - ``text_if_replay.jsonl`` (4,000 examples from ungated ``HuggingFaceTB/smoltalk``)

Fully resumable: caches generated script JSONs locally and skips existing valid ``.flac`` clips.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

import modal


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "callcenter_stage2b"
ENV_PATH = REPO_ROOT / ".env"

SAMPLE_RATE = 16_000
QWEN_MODEL_ID = "Qwen/Qwen3-4B"
QWEN_TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
ELEVENLABS_MODEL_ID = "eleven_v3"
ELEVENLABS_OUTPUT_FORMAT = "mp3_44100_128"

QWEN_TTS_INSTRUCT = {
    "angry": "Speak in an angry, impatient, frustrated tone with sharp emphasis and raised energy.",
    "sad": "Speak in a sad, tired, defeated, softly disappointed tone with slower pacing.",
    "fear": "Speak in an anxious, panicked, worried, urgent tone.",
    "calm": "Speak in a calm, polite, relaxed, conversational neutral tone.",
}

# Speaker-disjoint ElevenLabs premade voice IDs
TRAIN_VOICES = [
    "EXAVITQu4vr4xnSDxMaL",
    "JBFqnCBsd6RMkjVDRZzb",
    "TX3LPaxmHKxFdv7VOQHJ",
    "Xb7hH8MSUJpSbSDYk0k2",
    "XrExE9yKIg1WjnnlVkGX",
    "bIHbv24MWmeRgasZH58o",
    "cgSgspJ2msm6clMCkdW9",
]
TEST_VOICES = [
    "iP95p4xoKVk53GoZ742B",
    "nPczCjzI2devNBz1zQrb",
]

DOMAINS = [
    "billing and double charges",
    "delayed or lost packages",
    "refunds and return credits",
    "subscription cancellations",
    "account lockouts and fraud alerts",
    "broken or wrong items received",
    "flight and hotel booking changes",
    "internet and mobile service outages",
    "warranty and repair claims",
    "promo code and discount issues",
]

EMOTION_TAGS = {
    "angry": "[angry]",
    "sad": "[sad]",
    "fear": "[fearful]",
    "calm": "[calm]",
}

CALLCENTER_SYSTEM_PROMPT = (
    "You are a helpful, empathetic customer support voice agent. "
    "Listen carefully to both what the caller says and how they feel. "
    "Respond in 2 to 3 natural spoken sentences with no markdown, no bullet points, "
    "and no special formatting. Adapt your tone to the caller: de-escalate warmly "
    "when they sound angry, reassure gently when they sound sad or anxious, and "
    "be friendly and concise when they sound calm."
)

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up the status, tracking, and details of a customer order by its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The customer's order identifier, e.g. ORD-48291.",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a refund to the customer's original payment method for a specific order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID to refund.",
                    },
                    "amount": {
                        "type": "number",
                        "description": "Refund amount in USD.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short reason for the refund.",
                    },
                },
                "required": ["order_id", "amount", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_subscription",
            "description": "Cancel an active customer subscription plan.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {
                        "type": "string",
                        "description": "Customer account email address.",
                    },
                    "plan_name": {
                        "type": "string",
                        "description": "Name of the subscription plan to cancel.",
                    },
                },
                "required": ["email", "plan_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_password",
            "description": "Send a password reset link to the customer's registered email address.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {
                        "type": "string",
                        "description": "Customer account email address.",
                    }
                },
                "required": ["email"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_ticket",
            "description": "Escalate a complex or urgent customer issue to a senior support specialist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "issue_summary": {
                        "type": "string",
                        "description": "Concise summary of the customer's issue.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "urgent"],
                        "description": "Ticket urgency level.",
                    },
                },
                "required": ["issue_summary", "priority"],
            },
        },
    },
]

TOOL_REQUIRED_PARAMS = {
    t["function"]["name"]: set(t["function"]["parameters"]["required"])
    for t in TOOLS_SCHEMA
}


def build_qwen3_tool_system_prompt() -> str:
    """Standard Qwen3 tool-calling system prompt format."""
    tools_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in TOOLS_SCHEMA)
    return (
        "You are a helpful customer support voice assistant. "
        "When the caller provides all required details for a tool action, call the appropriate tool. "
        "If required information is missing or no tool is needed, reply in 1 to 2 natural spoken sentences "
        "with no markdown or bullet points.\n\n"
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        f"{tools_lines}\n"
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>"
    )


TOOL_SYSTEM_PROMPT = build_qwen3_tool_system_prompt()


# ---------------------------------------------------------------------------
# Modal App for Fast Batched Qwen/Qwen3-4B Script Generation on L40S
# ---------------------------------------------------------------------------

app = modal.App("gpt-hear-stage2b-scriptgen")
model_volume = modal.Volume.from_name("gpt-hear-model-cache", create_if_missing=True)
callcenter_volume = modal.Volume.from_name("gpt-hear-callcenter-data", create_if_missing=True)

qwen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.51.3",
        "accelerate",
    )
    .env({"HF_HOME": "/models/huggingface"})
)

qwen_tts_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "sox", "libsndfile1")
    .pip_install(
        "torch==2.7.1",
        "torchaudio==2.7.1",
        "qwen-tts",
        "soundfile",
        "scipy",
        "numpy",
    )
    .env({"HF_HOME": "/models/huggingface"})
)


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    text = text.strip()
    # Strip optional markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _clean_spoken(text: Any) -> str:
    s = str(text or "").strip()
    s = re.sub(r"[*_`#]+", "", s)
    s = re.sub(r"^\s*[-•]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\s+", " ", s).strip()
    # Remove any accidental inline emotion tags in caller_text
    s = re.sub(r"^\[[a-zA-Z_ ]+\]\s*", "", s).strip()
    return s


def _validate_tool_call(name: str, args: Any) -> dict[str, Any] | None:
    if name not in TOOL_REQUIRED_PARAMS or not isinstance(args, dict):
        return None
    req = TOOL_REQUIRED_PARAMS[name]
    if not req.issubset(args.keys()):
        return None
    cleaned: dict[str, Any] = {}
    for k in req:
        v = args[k]
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        if k == "amount":
            try:
                v = round(float(str(v).replace("$", "").replace(",", "").strip()), 2)
            except (TypeError, ValueError):
                return None
            if v <= 0:
                return None
        elif k == "priority":
            v = str(v).lower().strip()
            if v not in {"low", "medium", "high", "urgent"}:
                v = "high"
        else:
            v = str(v).strip()
        cleaned[k] = v
    return cleaned


@app.function(
    image=qwen_image,
    gpu="L40S",
    volumes={"/models": model_volume},
    timeout=1800,
)
def generate_batch_json_modal(
    prompts: list[dict[str, Any]],
    batch_size: int = 16,
    max_new_tokens: int = 360,
) -> list[dict[str, Any]]:
    """Run batched Qwen/Qwen3-4B generation with strict JSON parsing and retries."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"[modal] Loading {QWEN_MODEL_ID} from /models/huggingface...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    print(f"[modal] Model loaded in {time.time() - t0:.1f}s. Total prompts={len(prompts)}", flush=True)

    results: list[dict[str, Any] | None] = [None] * len(prompts)
    pending_indices = list(range(len(prompts)))

    def _is_valid(kind: str, meta: dict[str, Any], obj: dict[str, Any]) -> dict[str, Any] | None:
        if kind == "paired":
            ct = _clean_spoken(obj.get("caller_text"))
            ra = _clean_spoken(obj.get("reply_angry"))
            rs = _clean_spoken(obj.get("reply_sad"))
            rc = _clean_spoken(obj.get("reply_calm"))
            if len(ct) >= 15 and len(ra) >= 30 and len(rs) >= 30 and len(rc) >= 25:
                return {
                    "domain": meta["domain"],
                    "caller_text": ct,
                    "replies": {"angry": ra, "sad": rs, "calm": rc},
                }
            return None

        if kind == "multiturn":
            c1 = _clean_spoken(obj.get("turn1_caller"))
            a1 = _clean_spoken(obj.get("turn1_agent"))
            c2 = _clean_spoken(obj.get("turn2_caller"))
            a2 = _clean_spoken(obj.get("turn2_agent"))
            if len(c1) >= 15 and len(a1) >= 25 and len(c2) >= 12 and len(a2) >= 25:
                return {
                    "domain": meta["domain"],
                    "turns": [
                        {"emotion": meta["turn1_emotion"], "caller_text": c1, "answer": a1},
                        {"emotion": meta["turn2_emotion"], "caller_text": c2, "answer": a2},
                    ],
                }
            return None

        if kind == "tool_call":
            ct = _clean_spoken(obj.get("caller_text"))
            cleaned_args = _validate_tool_call(meta["tool_name"], obj.get("arguments"))
            if len(ct) >= 15 and cleaned_args is not None:
                payload = json.dumps(
                    {"name": meta["tool_name"], "arguments": cleaned_args},
                    ensure_ascii=False,
                )
                return {
                    "tool_name": meta["tool_name"],
                    "is_tool_call": True,
                    "emotion": meta["emotion"],
                    "caller_text": ct,
                    "answer": f"<tool_call>\n{payload}\n</tool_call>",
                }
            return None

        if kind == "no_tool":
            ct = _clean_spoken(obj.get("caller_text"))
            rep = _clean_spoken(obj.get("reply"))
            if len(ct) >= 12 and len(rep) >= 20 and "<tool_call>" not in rep:
                return {
                    "tool_name": None,
                    "is_tool_call": False,
                    "emotion": meta["emotion"],
                    "caller_text": ct,
                    "answer": rep,
                }
            return None

        return None

    for attempt in range(5):
        if not pending_indices:
            break
        temp = 0.85 if attempt == 0 else max(0.55, 0.85 - 0.1 * attempt)
        print(
            f"[modal] Pass {attempt + 1}/5: generating {len(pending_indices)} items "
            f"(batch_size={batch_size}, temp={temp:.2f})...",
            flush=True,
        )
        next_pending: list[int] = []
        for start in range(0, len(pending_indices), batch_size):
            batch_idx = pending_indices[start : start + batch_size]
            texts = []
            for idx in batch_idx:
                p = prompts[idx]
                messages = [
                    {"role": "system", "content": p["system"]},
                    {"role": "user", "content": p["user"]},
                ]
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                texts.append(rendered)

            enc = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.92,
                    pad_token_id=tokenizer.pad_token_id,
                )
            decoded = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
            for idx, raw in zip(batch_idx, decoded):
                p = prompts[idx]
                obj = _extract_json_obj(raw)
                valid = _is_valid(p["kind"], p["meta"], obj) if obj else None
                if valid is not None:
                    results[idx] = valid
                else:
                    next_pending.append(idx)

            done_cnt = sum(1 for r in results if r is not None)
            if (start // batch_size) % 5 == 0 or start + batch_size >= len(pending_indices):
                print(
                    f"[modal] Progress: {done_cnt}/{len(prompts)} valid ({time.time() - t0:.1f}s)",
                    flush=True,
                )

        pending_indices = next_pending

    if pending_indices:
        raise RuntimeError(f"Failed to generate {len(pending_indices)} valid JSON items after 5 passes.")

    print(f"[modal] Finished all {len(prompts)} scripts in {time.time() - t0:.1f}s!", flush=True)
    return [r for r in results if r is not None]


@app.function(
    image=qwen_tts_image,
    gpu="L40S",
    volumes={"/models": model_volume, "/callcenter": callcenter_volume},
    timeout=3600,
)
def synthesize_qwen_tts_modal(
    dataset_subdir: str = "callcenter_stage2b",
    batch_size: int = 8,
) -> dict[str, Any]:
    """Synthesize remaining clips directly into Modal volume using Qwen3-TTS-12Hz-1.7B-CustomVoice."""
    from math import gcd
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    data_dir = Path("/callcenter") / dataset_subdir
    paired = json.loads((data_dir / "scripts_paired.json").read_text(encoding="utf-8"))
    multiturn = json.loads((data_dir / "scripts_multiturn.json").read_text(encoding="utf-8"))
    tools = json.loads((data_dir / "scripts_tools.json").read_text(encoding="utf-8"))

    t0 = time.time()
    print(f"[qwen-tts] Loading {QWEN_TTS_MODEL_ID} on L40S (bfloat16, sdpa)...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        QWEN_TTS_MODEL_ID,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model_volume.commit()

    supported = list(model.get_supported_speakers())
    print(f"[qwen-tts] Supported speakers ({len(supported)}): {supported}", flush=True)

    # Pick speaker-disjoint train/test splits favoring English-friendly voices
    preferred_test = [s for s in ("Aiden", "Serena") if s in supported]
    if len(preferred_test) < 2:
        preferred_test = supported[-2:]
    qwen_test_speakers = preferred_test[:2]
    qwen_train_speakers = [s for s in supported if s not in qwen_test_speakers]
    print(
        f"[qwen-tts] Speaker-disjoint split -> train({len(qwen_train_speakers)}): "
        f"{qwen_train_speakers} | test({len(qwen_test_speakers)}): {qwen_test_speakers}",
        flush=True,
    )

    def _valid_flac(path: Path) -> float | None:
        if not path.exists() or path.stat().st_size == 0:
            return None
        try:
            info = sf.info(str(path))
            if info.frames <= 0 or info.samplerate != SAMPLE_RATE or info.channels != 1:
                return None
            return round(info.frames / info.samplerate, 3)
        except Exception:
            return None

    def _save_flac(wav: Any, sr: int, path: Path) -> float:
        arr = wav.detach().cpu().float().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != SAMPLE_RATE:
            g = gcd(sr, SAMPLE_RATE)
            arr = resample_poly(arr, SAMPLE_RATE // g, sr // g).astype(np.float32)
        arr = np.clip(arr, -1.0, 1.0)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.flac")
        sf.write(str(tmp), arr, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        tmp.replace(path)
        return round(len(arr) / SAMPLE_RATE, 3)

    # Build unified clip list with speaker-disjoint Qwen3-TTS speaker assignment
    jobs: list[dict[str, Any]] = []
    for idx, sc in enumerate(paired):
        sp_pool = qwen_train_speakers if sc["split"] == "train" else qwen_test_speakers
        q_speaker = sp_pool[idx % len(sp_pool)]
        for emo in ("angry", "sad", "calm"):
            rel = Path("audio") / "paired" / sc["split"] / f"{sc['scenario_id']}_{emo}.flac"
            jobs.append(
                {
                    "key": f"paired:{sc['scenario_id']}_{emo}",
                    "text": sc["caller_text"],
                    "emotion": emo,
                    "q_speaker": q_speaker,
                    "orig_voice": sc["voice"],
                    "rel_path": rel,
                }
            )

    for idx, dlg in enumerate(multiturn):
        sp_pool = qwen_train_speakers if dlg["split"] == "train" else qwen_test_speakers
        q_speaker = sp_pool[idx % len(sp_pool)]
        for t_idx, turn in enumerate(dlg["turns"]):
            rel = Path("audio") / "multiturn" / dlg["split"] / f"{dlg['id']}_t{t_idx + 1}.flac"
            jobs.append(
                {
                    "key": f"mt:{dlg['id']}_t{t_idx + 1}",
                    "text": turn["caller_text"],
                    "emotion": turn["emotion"],
                    "q_speaker": q_speaker,
                    "orig_voice": dlg["voice"],
                    "rel_path": rel,
                }
            )

    for idx, ex in enumerate(tools):
        sp_pool = qwen_train_speakers if ex["split"] == "train" else qwen_test_speakers
        q_speaker = sp_pool[idx % len(sp_pool)]
        rel = Path("audio") / "tools" / ex["split"] / f"{ex['id']}.flac"
        jobs.append(
            {
                "key": f"tool:{ex['id']}",
                "text": ex["caller_text"],
                "emotion": ex["emotion"],
                "q_speaker": q_speaker,
                "orig_voice": ex["voice"],
                "rel_path": rel,
            }
        )

    durations: dict[str, float] = {}
    actual_voice: dict[str, str] = {}
    pending: list[dict[str, Any]] = []
    preserved_elevenlabs = 0

    for j in jobs:
        dur = _valid_flac(data_dir / j["rel_path"])
        if dur is not None:
            durations[j["key"]] = dur
            actual_voice[j["key"]] = f"elevenlabs:{j['orig_voice']}"
            preserved_elevenlabs += 1
        else:
            pending.append(j)

    print(
        f"[qwen-tts] Total clips={len(jobs)}, preserved existing={preserved_elevenlabs}, "
        f"to synthesize={len(pending)}",
        flush=True,
    )

    # Probe 2-clip batching first
    effective_batch = 1
    if len(pending) >= 2 and batch_size > 1:
        try:
            probe = pending[:2]
            t_probe = time.time()
            wavs, sr = model.generate_custom_voice(
                text=[p["text"] for p in probe],
                language=["English"] * len(probe),
                speaker=[p["q_speaker"] for p in probe],
                instruct=[QWEN_TTS_INSTRUCT[p["emotion"]] for p in probe],
            )
            if len(wavs) == 2:
                for p_item, w in zip(probe, wavs):
                    dur = _save_flac(w, sr, data_dir / p_item["rel_path"])
                    durations[p_item["key"]] = dur
                    actual_voice[p_item["key"]] = f"qwen3_tts:{p_item['q_speaker']}"
                pending = pending[2:]
                effective_batch = batch_size
                print(
                    f"[qwen-tts] 2-clip batch probe succeeded in {time.time() - t_probe:.1f}s "
                    f"(sr={sr})! Using batch_size={effective_batch}.",
                    flush=True,
                )
        except Exception as exc:
            print(f"[qwen-tts] Batch probe failed ({exc}); falling back to sequential.", flush=True)
            effective_batch = 1

    synthesized = len(jobs) - preserved_elevenlabs - len(pending)
    t_synth = time.time()
    total_to_synth = len(jobs) - preserved_elevenlabs

    for start in range(0, len(pending), effective_batch):
        chunk = pending[start : start + effective_batch]
        try:
            if len(chunk) == 1:
                c = chunk[0]
                wavs, sr = model.generate_custom_voice(
                    text=c["text"],
                    language="English",
                    speaker=c["q_speaker"],
                    instruct=QWEN_TTS_INSTRUCT[c["emotion"]],
                )
            else:
                wavs, sr = model.generate_custom_voice(
                    text=[c["text"] for c in chunk],
                    language=["English"] * len(chunk),
                    speaker=[c["q_speaker"] for c in chunk],
                    instruct=[QWEN_TTS_INSTRUCT[c["emotion"]] for c in chunk],
                )
            for c, w in zip(chunk, wavs):
                dur = _save_flac(w, sr, data_dir / c["rel_path"])
                durations[c["key"]] = dur
                actual_voice[c["key"]] = f"qwen3_tts:{c['q_speaker']}"
                synthesized += 1
        except Exception as exc:
            print(f"[qwen-tts] Batch error ({exc}); retrying chunk sequentially...", flush=True)
            for c in chunk:
                wavs, sr = model.generate_custom_voice(
                    text=c["text"],
                    language="English",
                    speaker=c["q_speaker"],
                    instruct=QWEN_TTS_INSTRUCT[c["emotion"]],
                )
                dur = _save_flac(wavs[0], sr, data_dir / c["rel_path"])
                durations[c["key"]] = dur
                actual_voice[c["key"]] = f"qwen3_tts:{c['q_speaker']}"
                synthesized += 1

        if synthesized % 64 == 0 or start + effective_batch >= len(pending):
            elapsed = time.time() - t_synth
            rate = max(synthesized, 1) / max(elapsed, 0.1)
            eta = max(total_to_synth - synthesized, 0) / max(rate, 0.01)
            print(
                f"[qwen-tts] {synthesized}/{total_to_synth} synthesized "
                f"({elapsed:.0f}s elapsed, ~{eta:.0f}s ETA)",
                flush=True,
            )
        if synthesized % 256 == 0:
            callcenter_volume.commit()

    # Write all 6 JSONL manifests directly on the volume
    paired_train, paired_test = [], []
    for sc in paired:
        for emo in ("angry", "sad", "calm"):
            key = f"paired:{sc['scenario_id']}_{emo}"
            rel = Path("audio") / "paired" / sc["split"] / f"{sc['scenario_id']}_{emo}.flac"
            row = {
                "id": f"{sc['scenario_id']}_{emo}",
                "scenario_id": sc["scenario_id"],
                "domain": sc["domain"],
                "emotion": emo,
                "voice": actual_voice[key],
                "caller_text": sc["caller_text"],
                "audio_path": str(rel),
                "answer": sc["replies"][emo],
                "system_prompt": CALLCENTER_SYSTEM_PROMPT,
                "duration_s": durations[key],
            }
            (paired_train if sc["split"] == "train" else paired_test).append(row)

    _write_jsonl(data_dir / "paired_train.jsonl", paired_train)
    _write_jsonl(data_dir / "paired_test.jsonl", paired_test)

    mt_train, mt_test = [], []
    for dlg in multiturn:
        turns_out = []
        for t_idx, turn in enumerate(dlg["turns"]):
            key = f"mt:{dlg['id']}_t{t_idx + 1}"
            rel = Path("audio") / "multiturn" / dlg["split"] / f"{dlg['id']}_t{t_idx + 1}.flac"
            turns_out.append(
                {
                    "emotion": turn["emotion"],
                    "voice": actual_voice[key],
                    "caller_text": turn["caller_text"],
                    "audio_path": str(rel),
                    "answer": turn["answer"],
                    "duration_s": durations[key],
                }
            )
        row = {
            "id": dlg["id"],
            "domain": dlg["domain"],
            "voice": turns_out[0]["voice"],
            "system_prompt": CALLCENTER_SYSTEM_PROMPT,
            "turns": turns_out,
        }
        (mt_train if dlg["split"] == "train" else mt_test).append(row)

    _write_jsonl(data_dir / "multiturn_train.jsonl", mt_train)
    _write_jsonl(data_dir / "multiturn_test.jsonl", mt_test)

    tools_train, tools_test = [], []
    for ex in tools:
        key = f"tool:{ex['id']}"
        rel = Path("audio") / "tools" / ex["split"] / f"{ex['id']}.flac"
        row = {
            "id": ex["id"],
            "tool_name": ex["tool_name"],
            "is_tool_call": ex["is_tool_call"],
            "emotion": ex["emotion"],
            "voice": actual_voice[key],
            "caller_text": ex["caller_text"],
            "audio_path": str(rel),
            "answer": ex["answer"],
            "system_prompt": TOOL_SYSTEM_PROMPT,
            "duration_s": durations[key],
        }
        (tools_train if ex["split"] == "train" else tools_test).append(row)

    _write_jsonl(data_dir / "tools_train.jsonl", tools_train)
    _write_jsonl(data_dir / "tools_test.jsonl", tools_test)

    # Verify all 1,220 FLAC files on volume
    checked = 0
    bad = []
    total_dur = 0.0
    for name in (
        "paired_train.jsonl",
        "paired_test.jsonl",
        "multiturn_train.jsonl",
        "multiturn_test.jsonl",
        "tools_train.jsonl",
        "tools_test.jsonl",
    ):
        for line in (data_dir / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            paths = [t["audio_path"] for t in r["turns"]] if "turns" in r else [r["audio_path"]]
            for ap in paths:
                checked += 1
                d_s = _valid_flac(data_dir / ap)
                if d_s is None:
                    bad.append(ap)
                else:
                    total_dur += d_s
    if bad:
        raise RuntimeError(f"Found {len(bad)} invalid FLAC files on volume: {bad[:5]}")

    text_if_count = 0
    text_if_path = data_dir / "text_if_replay.jsonl"
    if text_if_path.exists():
        text_if_count = sum(1 for l in text_if_path.read_text(encoding="utf-8").splitlines() if l.strip())

    meta = {
        "dataset": "stage2b-english-callcenter",
        "sample_rate": SAMPLE_RATE,
        "format": "flac_mono_16k",
        "script_model": QWEN_MODEL_ID,
        "tts_models": {
            "elevenlabs_preserved": {
                "model": ELEVENLABS_MODEL_ID,
                "clips": preserved_elevenlabs,
            },
            "qwen3_tts": {
                "model": QWEN_TTS_MODEL_ID,
                "clips": synthesized,
                "train_speakers": qwen_train_speakers,
                "test_speakers": qwen_test_speakers,
                "batch_size": effective_batch,
            },
        },
        "domains": DOMAINS,
        "components": {
            "paired": {
                "train_scenarios": len(paired_train) // 3,
                "train_clips": len(paired_train),
                "test_scenarios": len(paired_test) // 3,
                "test_clips": len(paired_test),
                "train_duration_s": round(sum(r["duration_s"] for r in paired_train), 1),
                "test_duration_s": round(sum(r["duration_s"] for r in paired_test), 1),
            },
            "multiturn": {
                "train_dialogues": len(mt_train),
                "train_clips": sum(len(r["turns"]) for r in mt_train),
                "test_dialogues": len(mt_test),
                "test_clips": sum(len(r["turns"]) for r in mt_test),
                "train_duration_s": round(sum(t["duration_s"] for r in mt_train for t in r["turns"]), 1),
                "test_duration_s": round(sum(t["duration_s"] for r in mt_test for t in r["turns"]), 1),
            },
            "tools": {
                "train_clips": len(tools_train),
                "test_clips": len(tools_test),
                "train_tool_calls": sum(1 for r in tools_train if r["is_tool_call"]),
                "train_no_tool": sum(1 for r in tools_train if not r["is_tool_call"]),
                "test_tool_calls": sum(1 for r in tools_test if r["is_tool_call"]),
                "test_no_tool": sum(1 for r in tools_test if not r["is_tool_call"]),
                "train_duration_s": round(sum(r["duration_s"] for r in tools_train), 1),
                "test_duration_s": round(sum(r["duration_s"] for r in tools_test), 1),
            },
            "text_if_replay": {
                "examples": text_if_count,
            },
        },
        "audio_verification": {
            "verified_audio_clips": checked,
            "corrupt_or_empty": 0,
            "total_duration_s": round(total_dur, 1),
            "total_duration_min": round(total_dur / 60.0, 2),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    callcenter_volume.commit()
    print("[qwen-tts] Committed manifests + meta.json to Modal volume!", flush=True)
    return meta


# ---------------------------------------------------------------------------
# Prompt Builders (Rich Diversity Hints for Qwen3-4B)
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Sarah", "Marcus", "Elena", "David", "Priya", "Jordan", "Hannah", "Carlos",
    "Mei", "Liam", "Nadia", "Kevin", "Rachel", "Omar", "Chloe", "Trevor",
    "Aisha", "Daniel", "Sofia", "Brian", "Tessa", "Victor", "Grace", "Noah",
]
LAST_NAMES = [
    "Miller", "Patel", "Nguyen", "Brooks", "Garcia", "Kim", "Foster", "Reed",
    "Bennett", "Chavez", "Walsh", "Kaur", "Hayes", "Morales", "Park", "Griffin",
    "Diaz", "Price", "Cooper", "Ross", "Morgan", "Bell", "Murphy", "Rivera",
]
EMAIL_DOMAINS = ["gmail.com", "outlook.com", "yahoo.com", "icloud.com", "proton.me"]
PLAN_NAMES = [
    "Pro Monthly", "Family Plus", "Premium Annual", "Starter Cloud",
    "Unlimited Stream", "Business Basic", "VIP Delivery", "Gold Membership",
]
SUB_TOPICS: dict[str, list[str]] = {
    "billing and double charges": [
        "charged twice for the same monthly bill",
        "unexpected renewal charge after turning off auto-pay",
        "wrong tax or fee added to an invoice",
        "pending hold never dropped after cancellation",
        "charged for an upgraded tier never requested",
    ],
    "delayed or lost packages": [
        "package marked delivered but never arrived at the doorstep",
        "express overnight shipment stuck in transit for five days",
        "tracking number has not updated since last Tuesday",
        "gift delivery missed a birthday despite paying extra shipping",
        "courier left the parcel at the wrong building",
    ],
    "refunds and return credits": [
        "returned an item two weeks ago and still no refund",
        "received only a partial refund instead of the full amount",
        "refund went to an expired card instead of the new one",
        "store credit issued when cash refund to card was promised",
        "return label fee deducted even though the item was defective",
    ],
    "subscription cancellations": [
        "cancel button missing on the website and keeps looping",
        "already canceled last month but got billed again today",
        "want to cancel a free trial before it converts tonight",
        "paused membership resumed automatically without notice",
        "cannot cancel annual plan through the mobile app",
    ],
    "account lockouts and fraud alerts": [
        "locked out of account after a failed verification code",
        "unrecognized login alert from another state",
        "card declined due to a false fraud hold while traveling",
        "password reset emails never arrive in inbox",
        "two-factor authentication stuck on an old phone number",
    ],
    "broken or wrong items received": [
        "ordered a blue medium jacket and got a red extra-large",
        "coffee maker arrived with a cracked glass carafe",
        "headphones missing the charging cable in the box",
        "laptop screen arrived with dead pixels out of the box",
        "received someone else's order with a different packing slip",
    ],
    "flight and hotel booking changes": [
        "connecting flight canceled and need rebooking tonight",
        "hotel reservation shows wrong check-in date",
        "need to move a return flight by two days for a family emergency",
        "paid for a quiet non-smoking room but booked into a standard room",
        "name typo on airline ticket needs urgent correction",
    ],
    "internet and mobile service outages": [
        "home fiber internet has been down all morning during remote work",
        "mobile data stopped working right after switching SIM cards",
        "router keeps dropping connection every ten minutes",
        "no cell signal at home since neighborhood tower maintenance",
        "billed for gigabit speed but getting less than twenty megabits",
    ],
    "warranty and repair claims": [
        "dishwasher stopped draining three months into one-year warranty",
        "phone battery swelling under extended protection plan",
        "repair center sent the tablet back with the same broken speaker",
        "warranty claim denied without explanation",
        "waiting three weeks for a replacement power adapter under warranty",
    ],
    "promo code and discount issues": [
        "twenty percent welcome coupon did not apply at checkout",
        "student discount disappeared after renewing membership",
        "referral credit missing after friend completed first order",
        "price dropped forty dollars the day after purchase",
        "gift card balance zeroed out after a failed checkout attempt",
    ],
}


def build_all_script_prompts(
    n_paired_train: int = 200,
    n_paired_test: int = 20,
    n_mt_train: int = 150,
    n_mt_test: int = 15,
    n_tools_train: int = 200,
    n_tools_test: int = 30,
) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int]]]:
    rng = random.Random(2026)
    prompts: list[dict[str, Any]] = []
    slices: dict[str, tuple[int, int]] = {}

    # 1. Paired Emotion Complaints (220 total = 22 per domain: 20 train + 2 test)
    paired_sys = (
        "You create realistic English customer-service phone call training data. "
        "Output ONLY a single valid JSON object with exactly these 4 string keys:\n"
        '  "caller_text": ONE natural 1-2 sentence spoken customer complaint (no emotion labels, '
        "no stage directions, sounds natural whether spoken angrily, sadly, or calmly).\n"
        '  "reply_angry": 2-3 natural spoken sentences from a support agent to an ANGRY caller '
        "(warm immediate apology, calm de-escalation, clear ownership, concrete next step). "
        "ZERO markdown, ZERO bullet points, ZERO asterisks.\n"
        '  "reply_sad": 2-3 natural spoken sentences to a SAD/defeated caller '
        "(gentle empathy, reassuring tone, supportive concrete next step). ZERO markdown.\n"
        '  "reply_calm": 2-3 natural spoken sentences to a CALM/polite caller '
        "(friendly, concise, efficient help without over-apologizing). ZERO markdown."
    )
    p_start = len(prompts)
    paired_total = n_paired_train + n_paired_test
    per_dom = paired_total // len(DOMAINS)  # 22
    for d in DOMAINS:
        subs = SUB_TOPICS[d]
        for i in range(per_dom):
            sub = subs[i % len(subs)]
            amt = rng.choice([19, 29, 45, 58, 79, 95, 120, 149, 185, 240, 310])
            days = rng.choice(["two days", "four days", "a week", "ten days", "two weeks"])
            prompts.append(
                {
                    "kind": "paired",
                    "system": paired_sys,
                    "user": (
                        f"Domain: {d}. Specific situation: {sub}. "
                        f"Optional natural detail hint: around ${amt} or {days} (variation #{i + 1}). "
                        "Return ONLY the JSON object."
                    ),
                    "meta": {"domain": d, "dom_idx": i},
                }
            )
    slices["paired"] = (p_start, len(prompts))

    # 2. Multi-Turn Dialogues (165 total = 150 train + 15 test)
    mt_sys = (
        "You create realistic 2-turn English customer-service phone call dialogues. "
        "Output ONLY a single valid JSON object with exactly these 4 string keys:\n"
        '  "turn1_caller": 1-2 natural spoken sentences introducing a specific concrete detail '
        "(order number, exact dollar amount, date, or plan name).\n"
        '  "turn1_agent": 2-3 natural spoken sentences adapting to the caller emotion, acknowledging '
        "that detail, and asking a clarifying question or proposing a fix. ZERO markdown or bullets.\n"
        '  "turn2_caller": 1-2 natural spoken follow-up sentences explicitly referring back to '
        "Turn 1's concrete detail (e.g. asking when that exact dollar amount returns or confirming the order/plan).\n"
        '  "turn2_agent": 2-3 natural spoken sentences answering accurately while referencing '
        "Turn 1's exact detail. ZERO markdown, ZERO bullet points, ZERO asterisks."
    )
    mt_start = len(prompts)
    # 165 total: 17 for first 5 domains (15 train + 2 test), 16 for last 5 domains (15 train + 1 test)
    t1_emos = ["angry", "sad", "fear", "calm"]
    for dom_i, d in enumerate(DOMAINS):
        cnt = 17 if dom_i < 5 else 16
        subs = SUB_TOPICS[d]
        for i in range(cnt):
            e1 = t1_emos[(dom_i * 3 + i) % len(t1_emos)]
            e2 = "calm" if e1 in ("angry", "calm") else rng.choice(["calm", "sad", "fear"])
            sub = subs[i % len(subs)]
            order_id = f"ORD-{rng.randint(10000, 99999)}"
            amt = rng.choice([24, 38, 45, 62, 89, 115, 160, 210, 275])
            plan = rng.choice(PLAN_NAMES)
            prompts.append(
                {
                    "kind": "multiturn",
                    "system": mt_sys,
                    "user": (
                        f"Domain: {d}. Situation: {sub}. "
                        f"Turn 1 caller sounds {e1}; Turn 2 caller sounds {e2}. "
                        f"Use realistic concrete detail(s) such as order {order_id}, ${amt}, or plan '{plan}' "
                        f"(variation #{i + 1}). Return ONLY the JSON object."
                    ),
                    "meta": {
                        "domain": d,
                        "dom_i": dom_i,
                        "idx_in_dom": i,
                        "turn1_emotion": e1,
                        "turn2_emotion": e2,
                    },
                }
            )
    slices["multiturn"] = (mt_start, len(prompts))

    # 3. Spoken Tool-Calling (230 total = 200 train + 30 test)
    # 5 tools x 39 = 195 (34 train + 5 test each) + 35 no_tool (30 train + 5 test) = 230
    tool_sys = (
        "You create realistic spoken English customer-service phone requests for tool-calling training. "
        "Output ONLY a single valid JSON object with exactly these 2 keys:\n"
        '  "caller_text": 1-2 natural spoken sentences as a caller would say on the phone, clearly stating '
        "all required parameter values.\n"
        '  "arguments": JSON object with the EXACT required parameters for the specified tool, matching caller_text '
        "(normalized email with @, numeric amount without $, valid priority string)."
    )
    notool_sys = (
        "You create realistic spoken English customer-service phone requests where the agent must NOT "
        "call a tool yet because a required parameter is missing (e.g. caller asks to check an order without "
        "giving an order ID, asks for a refund without order ID/amount, asks for password reset without email, "
        "or asks a general support policy question). "
        "Output ONLY a single valid JSON object with exactly these 2 string keys:\n"
        '  "caller_text": 1-2 natural spoken sentences.\n'
        '  "reply": 1-2 natural spoken sentences politely asking for the missing detail or answering concisely. '
        "ZERO markdown, ZERO bullet points, ZERO asterisks, ZERO tool tags."
    )
    tool_start = len(prompts)
    tool_desc_map = {
        t["function"]["name"]: json.dumps(t["function"], ensure_ascii=False)
        for t in TOOLS_SCHEMA
    }
    emos = ["angry", "calm", "sad", "fear"]

    for t_idx, tool_obj in enumerate(TOOLS_SCHEMA):
        tname = tool_obj["function"]["name"]
        for i in range(39):
            emo = emos[(t_idx + i) % len(emos)]
            fname = rng.choice(FIRST_NAMES)
            lname = rng.choice(LAST_NAMES)
            email = f"{fname.lower()}.{lname.lower()}{rng.choice(['', str(rng.randint(10,99))])}@{rng.choice(EMAIL_DOMAINS)}"
            order_id = f"ORD-{rng.randint(10000, 99999)}"
            amt = round(rng.uniform(12.0, 295.0), 2)
            plan = rng.choice(PLAN_NAMES)
            prio = rng.choice(["low", "medium", "high", "urgent"])
            hint = {
                "lookup_order": f"order_id='{order_id}'",
                "issue_refund": f"order_id='{order_id}', amount={amt}, realistic short reason",
                "cancel_subscription": f"email='{email}', plan_name='{plan}'",
                "reset_password": f"email='{email}'",
                "escalate_ticket": f"realistic issue_summary, priority='{prio}'",
            }[tname]
            prompts.append(
                {
                    "kind": "tool_call",
                    "system": tool_sys,
                    "user": (
                        f"Target tool: {tname}\nSchema: {tool_desc_map[tname]}\n"
                        f"Caller tone: {emo}. Use these exact values: {hint} (variation #{i + 1}). "
                        "Return ONLY the JSON object."
                    ),
                    "meta": {"tool_name": tname, "bucket_idx": i, "emotion": emo},
                }
            )

    notool_hints = [
        "wants to check an order status but forgot to mention the order ID",
        "wants a refund for a damaged item but did not give order ID or amount",
        "wants to cancel their subscription but did not give email or plan name",
        "wants a password reset link but did not give their email address",
        "asks a general question about return window or support hours",
    ]
    for i in range(35):
        emo = emos[i % len(emos)]
        hint = notool_hints[i % len(notool_hints)]
        prompts.append(
            {
                "kind": "no_tool",
                "system": notool_sys,
                "user": (
                    f"Scenario: caller {hint}. Caller tone: {emo} (variation #{i + 1}). "
                    "Return ONLY the JSON object."
                ),
                "meta": {"tool_name": None, "bucket_idx": i, "emotion": emo},
            }
        )
    slices["tools"] = (tool_start, len(prompts))
    return prompts, slices


def ensure_all_scripts(out_dir: Path, batch_size: int = 16) -> tuple[list, list, list]:
    paired_path = out_dir / "scripts_paired.json"
    mt_path = out_dir / "scripts_multiturn.json"
    tools_path = out_dir / "scripts_tools.json"

    if paired_path.exists() and mt_path.exists() and tools_path.exists():
        p = json.loads(paired_path.read_text(encoding="utf-8"))
        m = json.loads(mt_path.read_text(encoding="utf-8"))
        t = json.loads(tools_path.read_text(encoding="utf-8"))
        if len(p) == 220 and len(m) == 165 and len(t) == 230:
            print(
                f"[scripts] Loaded cached scripts: paired={len(p)}, multiturn={len(m)}, tools={len(t)}",
                flush=True,
            )
            return p, m, t

    prompts, slices = build_all_script_prompts()
    print(f"[scripts] Launching Modal L40S Qwen/Qwen3-4B for {len(prompts)} prompts...", flush=True)
    with modal.enable_output(), app.run():
        generated = generate_batch_json_modal.remote(prompts, batch_size=batch_size)

    # 1. Assemble paired (200 train + 20 test)
    p_raw = generated[slices["paired"][0] : slices["paired"][1]]
    p_train, p_test = [], []
    per_dom = 22
    for d_idx in range(len(DOMAINS)):
        chunk = p_raw[d_idx * per_dom : (d_idx + 1) * per_dom]
        p_train.extend(chunk[:20])
        p_test.extend(chunk[20:22])
    paired_all = []
    for idx, item in enumerate(p_train):
        item = dict(item)
        item["scenario_id"] = f"sc_{idx + 1:04d}"
        item["split"] = "train"
        item["voice"] = TRAIN_VOICES[idx % len(TRAIN_VOICES)]
        paired_all.append(item)
    for idx, item in enumerate(p_test):
        item = dict(item)
        item["scenario_id"] = f"sc_test_{idx + 1:04d}"
        item["split"] = "test"
        item["voice"] = TEST_VOICES[idx % len(TEST_VOICES)]
        paired_all.append(item)

    # 2. Assemble multiturn (150 train + 15 test)
    m_raw = generated[slices["multiturn"][0] : slices["multiturn"][1]]
    m_train, m_test = [], []
    cursor = 0
    for dom_i in range(len(DOMAINS)):
        cnt = 17 if dom_i < 5 else 16
        chunk = m_raw[cursor : cursor + cnt]
        cursor += cnt
        m_train.extend(chunk[:15])
        m_test.extend(chunk[15:])
    mt_all = []
    for idx, item in enumerate(m_train):
        item = dict(item)
        item["id"] = f"mt_{idx + 1:04d}"
        item["split"] = "train"
        item["voice"] = TRAIN_VOICES[idx % len(TRAIN_VOICES)]
        mt_all.append(item)
    for idx, item in enumerate(m_test):
        item = dict(item)
        item["id"] = f"mt_test_{idx + 1:04d}"
        item["split"] = "test"
        item["voice"] = TEST_VOICES[idx % len(TEST_VOICES)]
        mt_all.append(item)

    # 3. Assemble tools (200 train + 30 test)
    t_raw = generated[slices["tools"][0] : slices["tools"][1]]
    t_train, t_test = [], []
    cursor = 0
    for _ in range(len(TOOLS_SCHEMA)):
        chunk = t_raw[cursor : cursor + 39]
        cursor += 39
        t_train.extend(chunk[:34])
        t_test.extend(chunk[34:39])
    # no_tool: 35 -> 30 train + 5 test
    nt_chunk = t_raw[cursor : cursor + 35]
    t_train.extend(nt_chunk[:30])
    t_test.extend(nt_chunk[30:35])

    rng = random.Random(42)
    rng.shuffle(t_train)
    rng.shuffle(t_test)
    tools_all = []
    for idx, item in enumerate(t_train):
        item = dict(item)
        item["id"] = f"tool_{idx + 1:04d}"
        item["split"] = "train"
        item["voice"] = TRAIN_VOICES[idx % len(TRAIN_VOICES)]
        tools_all.append(item)
    for idx, item in enumerate(t_test):
        item = dict(item)
        item["id"] = f"tool_test_{idx + 1:04d}"
        item["split"] = "test"
        item["voice"] = TEST_VOICES[idx % len(TEST_VOICES)]
        tools_all.append(item)

    paired_path.write_text(json.dumps(paired_all, indent=2, ensure_ascii=False), encoding="utf-8")
    mt_path.write_text(json.dumps(mt_all, indent=2, ensure_ascii=False), encoding="utf-8")
    tools_path.write_text(json.dumps(tools_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[scripts] Saved cached scripts: paired={len(paired_all)}, "
        f"multiturn={len(mt_all)}, tools={len(tools_all)}",
        flush=True,
    )
    return paired_all, mt_all, tools_all


# ---------------------------------------------------------------------------
# ElevenLabs eleven_v3 TTS Synthesis (max_workers=2, MP3 -> 16 kHz mono FLAC)
# ---------------------------------------------------------------------------

class TTSStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.tts_calls = 0
        self.tts_chars = 0
        self.tts_skipped = 0
        self.retries = 0
        self.rate_limits_429 = 0

    def add_call(self, chars: int) -> None:
        with self._lock:
            self.tts_calls += 1
            self.tts_chars += chars

    def add_skip(self) -> None:
        with self._lock:
            self.tts_skipped += 1

    def add_retry(self, is_429: bool = False) -> None:
        with self._lock:
            self.retries += 1
            if is_429:
                self.rate_limits_429 += 1

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tts_model": ELEVENLABS_MODEL_ID,
                "tts_calls": self.tts_calls,
                "tts_chars": self.tts_chars,
                "tts_skipped_existing": self.tts_skipped,
                "retries": self.retries,
                "rate_limits_429": self.rate_limits_429,
            }


def load_elevenlabs_key() -> str:
    from dotenv import load_dotenv

    load_dotenv(ENV_PATH, override=True)
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not key:
        raise RuntimeError(f"ELEVENLABS_API_KEY not found in {ENV_PATH} or environment.")
    return key


def is_valid_flac(path: Path) -> float | None:
    import soundfile as sf

    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        info = sf.info(str(path))
        if info.frames <= 0 or info.samplerate != SAMPLE_RATE or info.channels != 1:
            return None
        return round(info.frames / info.samplerate, 3)
    except Exception:
        return None


def synthesize_elevenlabs_flac(
    api_key: str,
    text: str,
    voice_id: str,
    emotion: str,
    out_path: Path,
    stats: TTSStats,
    max_retries: int = 8,
) -> float:
    existing = is_valid_flac(out_path)
    if existing is not None:
        stats.add_skip()
        return existing

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tag = EMOTION_TAGS[emotion]
    tagged_text = f"{tag} {text}"
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format={ELEVENLABS_OUTPUT_FORMAT}"
    payload = json.dumps({"text": tagged_text, "model_id": ELEVENLABS_MODEL_ID}).encode("utf-8")

    delay = 1.5
    mp3_bytes: bytes | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                mp3_bytes = resp.read()
            break
        except urllib.error.HTTPError as err:
            body = ""
            try:
                body = err.read().decode("utf-8", errors="ignore")[:250]
            except Exception:
                pass
            if err.code in (401, 403):
                raise RuntimeError(f"ElevenLabs auth error HTTP {err.code}: {body}") from err
            is_429 = err.code == 429
            if attempt == max_retries - 1:
                raise RuntimeError(f"ElevenLabs HTTP {err.code} after {max_retries} attempts: {body}") from err
            stats.add_retry(is_429=is_429)
            sleep_s = delay + random.uniform(0.2, 1.0)
            print(
                f"[tts retry {attempt + 1}/{max_retries}] HTTP {err.code} ({'429' if is_429 else 'err'}), "
                f"sleeping {sleep_s:.1f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(sleep_s)
            delay = min(delay * 2.0, 25.0)
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            stats.add_retry(is_429=False)
            sleep_s = delay + random.uniform(0.2, 1.0)
            print(
                f"[tts retry {attempt + 1}/{max_retries}] {type(exc).__name__}: {exc}, "
                f"sleeping {sleep_s:.1f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(sleep_s)
            delay = min(delay * 2.0, 25.0)

    assert mp3_bytes is not None
    stats.add_call(len(tagged_text))

    tmp_path = out_path.with_suffix(".tmp.flac")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "flac",
            str(tmp_path),
        ],
        input=mp3_bytes,
        check=True,
    )
    dur = is_valid_flac(tmp_path)
    if dur is None:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg produced invalid FLAC for {out_path}")
    tmp_path.replace(out_path)
    return dur


# ---------------------------------------------------------------------------
# Component 4: Text-Only Instruction-Following Replay (4,000 examples)
# ---------------------------------------------------------------------------

REFUSAL_PATTERNS = [
    "i am a voice assistant",
    "as a voice assistant",
    "as an ai language model",
    "i don't have the ability to browse",
    "i cannot access the internet",
]


def _is_clean_text_if(prompt: str, answer: str) -> bool:
    if not prompt or not answer:
        return False
    if len(prompt) < 10 or len(prompt) > 3500:
        return False
    if len(answer) < 5 or len(answer) > 2100 or len(answer.split()) > 390:
        return False
    low = answer.lower()
    for pat in REFUSAL_PATTERNS:
        if pat in low:
            return False
    return True


def run_text_if_component(out_dir: Path, total_target: int = 4000) -> dict[str, Any]:
    out_path = out_dir / "text_if_replay.jsonl"
    if out_path.exists():
        lines = [l for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) == total_target:
            per_source = Counter(json.loads(l).get("source", "unknown") for l in lines)
            print(f"[text_if] Preserving existing {len(lines)} examples in {out_path.name}.", flush=True)
            return {"examples": len(lines), "per_source": dict(per_source), "preserved": True}

    from datasets import load_dataset

    plan = [
        ("smol-constraints", 2400),
        ("systemchats-30k", 800),
        ("smol-rewrite", 400),
        ("smol-summarize", 400),
    ]
    rows: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    per_source = Counter()

    for cfg, target in plan:
        print(f"[text_if] Streaming HuggingFaceTB/smoltalk/{cfg} (target={target})...", flush=True)
        ds = load_dataset("HuggingFaceTB/smoltalk", cfg, split="train", streaming=True)
        collected = 0
        for item in ds:
            msgs = item.get("messages") or []
            sys_msg, user_msg, asst_msg = "", "", ""
            for m in msgs:
                role = m.get("role")
                content = (m.get("content") or "").strip()
                if role == "system" and not sys_msg:
                    sys_msg = content
                elif role == "user" and not user_msg:
                    user_msg = content
                elif role == "assistant" and user_msg and not asst_msg:
                    asst_msg = content
                    break
            if not _is_clean_text_if(user_msg, asst_msg):
                continue
            norm = user_msg.strip().lower()
            if norm in seen_prompts:
                continue
            seen_prompts.add(norm)
            rows.append(
                {
                    "id": f"if_{len(rows) + 1:05d}",
                    "source": f"HuggingFaceTB/smoltalk:{cfg}",
                    "system_prompt": sys_msg or "You are a helpful assistant.",
                    "prompt": user_msg,
                    "answer": asst_msg,
                }
            )
            collected += 1
            per_source[cfg] += 1
            if collected >= target:
                break

    rng = random.Random(42)
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"if_{i + 1:05d}"

    _write_jsonl(out_path, rows)
    return {"examples": len(rows), "per_source": dict(per_source)}


# ---------------------------------------------------------------------------
# Synthesis Orchestration & Verification
# ---------------------------------------------------------------------------

def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.jsonl")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def synthesize_all_audio(
    out_dir: Path,
    paired: list[dict[str, Any]],
    multiturn: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    api_key: str,
    stats: TTSStats,
    max_workers: int = 2,
) -> dict[str, Any]:
    # Build unified job list: (key, text, voice_id, emotion, rel_path)
    jobs: list[tuple[str, str, str, str, Path]] = []

    for sc in paired:
        for emo in ("angry", "sad", "calm"):
            key = f"paired:{sc['scenario_id']}_{emo}"
            rel = Path("audio") / "paired" / sc["split"] / f"{sc['scenario_id']}_{emo}.flac"
            jobs.append((key, sc["caller_text"], sc["voice"], emo, rel))

    for dlg in multiturn:
        for t_idx, turn in enumerate(dlg["turns"]):
            key = f"mt:{dlg['id']}_t{t_idx + 1}"
            rel = Path("audio") / "multiturn" / dlg["split"] / f"{dlg['id']}_t{t_idx + 1}.flac"
            jobs.append((key, turn["caller_text"], dlg["voice"], turn["emotion"], rel))

    for ex in tools:
        key = f"tool:{ex['id']}"
        rel = Path("audio") / "tools" / ex["split"] / f"{ex['id']}.flac"
        jobs.append((key, ex["caller_text"], ex["voice"], ex["emotion"], rel))

    print(
        f"[tts] Synthesizing {len(jobs)} clips with ElevenLabs {ELEVENLABS_MODEL_ID} "
        f"(max_workers={max_workers})...",
        flush=True,
    )
    t0 = time.time()
    durations: dict[str, float] = {}

    def _run_job(job: tuple[str, str, str, str, Path]) -> tuple[str, float]:
        key, text, voice_id, emotion, rel = job
        dur = synthesize_elevenlabs_flac(
            api_key=api_key,
            text=text,
            voice_id=voice_id,
            emotion=emotion,
            out_path=out_dir / rel,
            stats=stats,
        )
        return key, dur

    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_job, j) for j in jobs]
        for fut in as_completed(futs):
            key, dur = fut.result()
            durations[key] = dur
            done += 1
            if done % 50 == 0 or done == len(jobs):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.1)
                eta = (len(jobs) - done) / max(rate, 0.01)
                print(
                    f"[tts] {done}/{len(jobs)} clips ({elapsed:.0f}s elapsed, ~{eta:.0f}s ETA, "
                    f"skipped={stats.tts_skipped}, 429s={stats.rate_limits_429})",
                    flush=True,
                )

    # Materialize JSONL manifests
    paired_train, paired_test = [], []
    for sc in paired:
        for emo in ("angry", "sad", "calm"):
            key = f"paired:{sc['scenario_id']}_{emo}"
            rel = Path("audio") / "paired" / sc["split"] / f"{sc['scenario_id']}_{emo}.flac"
            row = {
                "id": f"{sc['scenario_id']}_{emo}",
                "scenario_id": sc["scenario_id"],
                "domain": sc["domain"],
                "emotion": emo,
                "voice": sc["voice"],
                "caller_text": sc["caller_text"],
                "audio_path": str(rel),
                "answer": sc["replies"][emo],
                "system_prompt": CALLCENTER_SYSTEM_PROMPT,
                "duration_s": durations[key],
            }
            (paired_train if sc["split"] == "train" else paired_test).append(row)

    _write_jsonl(out_dir / "paired_train.jsonl", paired_train)
    _write_jsonl(out_dir / "paired_test.jsonl", paired_test)

    mt_train, mt_test = [], []
    for dlg in multiturn:
        turns_out = []
        for t_idx, turn in enumerate(dlg["turns"]):
            key = f"mt:{dlg['id']}_t{t_idx + 1}"
            rel = Path("audio") / "multiturn" / dlg["split"] / f"{dlg['id']}_t{t_idx + 1}.flac"
            turns_out.append(
                {
                    "emotion": turn["emotion"],
                    "voice": dlg["voice"],
                    "caller_text": turn["caller_text"],
                    "audio_path": str(rel),
                    "answer": turn["answer"],
                    "duration_s": durations[key],
                }
            )
        row = {
            "id": dlg["id"],
            "domain": dlg["domain"],
            "voice": dlg["voice"],
            "system_prompt": CALLCENTER_SYSTEM_PROMPT,
            "turns": turns_out,
        }
        (mt_train if dlg["split"] == "train" else mt_test).append(row)

    _write_jsonl(out_dir / "multiturn_train.jsonl", mt_train)
    _write_jsonl(out_dir / "multiturn_test.jsonl", mt_test)

    tools_train, tools_test = [], []
    for ex in tools:
        key = f"tool:{ex['id']}"
        rel = Path("audio") / "tools" / ex["split"] / f"{ex['id']}.flac"
        row = {
            "id": ex["id"],
            "tool_name": ex["tool_name"],
            "is_tool_call": ex["is_tool_call"],
            "emotion": ex["emotion"],
            "voice": ex["voice"],
            "caller_text": ex["caller_text"],
            "audio_path": str(rel),
            "answer": ex["answer"],
            "system_prompt": TOOL_SYSTEM_PROMPT,
            "duration_s": durations[key],
        }
        (tools_train if ex["split"] == "train" else tools_test).append(row)

    _write_jsonl(out_dir / "tools_train.jsonl", tools_train)
    _write_jsonl(out_dir / "tools_test.jsonl", tools_test)

    return {
        "paired": {
            "train_scenarios": len(paired_train) // 3,
            "train_clips": len(paired_train),
            "test_scenarios": len(paired_test) // 3,
            "test_clips": len(paired_test),
            "train_duration_s": round(sum(r["duration_s"] for r in paired_train), 1),
            "test_duration_s": round(sum(r["duration_s"] for r in paired_test), 1),
        },
        "multiturn": {
            "train_dialogues": len(mt_train),
            "train_clips": sum(len(r["turns"]) for r in mt_train),
            "test_dialogues": len(mt_test),
            "test_clips": sum(len(r["turns"]) for r in mt_test),
            "train_duration_s": round(sum(t["duration_s"] for r in mt_train for t in r["turns"]), 1),
            "test_duration_s": round(sum(t["duration_s"] for r in mt_test for t in r["turns"]), 1),
        },
        "tools": {
            "train_clips": len(tools_train),
            "test_clips": len(tools_test),
            "train_tool_calls": sum(1 for r in tools_train if r["is_tool_call"]),
            "train_no_tool": sum(1 for r in tools_train if not r["is_tool_call"]),
            "test_tool_calls": sum(1 for r in tools_test if r["is_tool_call"]),
            "test_no_tool": sum(1 for r in tools_test if not r["is_tool_call"]),
            "train_duration_s": round(sum(r["duration_s"] for r in tools_train), 1),
            "test_duration_s": round(sum(r["duration_s"] for r in tools_test), 1),
        },
    }


def verify_all_audio(out_dir: Path) -> dict[str, Any]:
    jsonl_files = [
        "paired_train.jsonl",
        "paired_test.jsonl",
        "multiturn_train.jsonl",
        "multiturn_test.jsonl",
        "tools_train.jsonl",
        "tools_test.jsonl",
    ]
    checked = 0
    bad: list[str] = []
    total_dur = 0.0
    for name in jsonl_files:
        p = out_dir / name
        if not p.exists():
            raise FileNotFoundError(f"Missing manifest: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            paths = [t["audio_path"] for t in row["turns"]] if "turns" in row else [row["audio_path"]]
            for ap in paths:
                checked += 1
                dur = is_valid_flac(out_dir / ap)
                if dur is None:
                    bad.append(ap)
                else:
                    total_dur += dur
    if bad:
        raise RuntimeError(f"Found {len(bad)} invalid/corrupt audio files, e.g. {bad[:5]}")
    return {
        "verified_audio_clips": checked,
        "corrupt_or_empty": 0,
        "total_duration_s": round(total_dur, 1),
        "total_duration_min": round(total_dur / 60.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Stage 2b English Call-Center dataset (zero-OpenAI).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=16, help="Qwen3-4B Modal batch size.")
    parser.add_argument("--tts-workers", type=int, default=2, help="ElevenLabs concurrency (max 2).")
    parser.add_argument("--scripts-only", action="store_true", help="Only run Modal Qwen3-4B script generation.")
    parser.add_argument(
        "--qwen-tts-modal",
        action="store_true",
        help="Synthesize remaining clips directly on Modal L40S using Qwen3-TTS-12Hz-1.7B-CustomVoice.",
    )
    parser.add_argument("--tts-batch-size", type=int, default=8, help="Qwen3-TTS Modal batch size.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.qwen_tts_modal:
        print("[main] Launching Modal L40S Qwen3-TTS-12Hz-1.7B-CustomVoice...", flush=True)
        with modal.enable_output(), app.run():
            meta = synthesize_qwen_tts_modal.remote(
                dataset_subdir="callcenter_stage2b",
                batch_size=args.tts_batch_size,
            )
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[done] Modal Qwen3-TTS finished! meta.json:\n" + json.dumps(meta, indent=2), flush=True)
        return

    # Step 1: Text scripts on Modal L40S (Qwen/Qwen3-4B)
    paired, multiturn, tools = ensure_all_scripts(out_dir, batch_size=args.batch_size)
    if args.scripts_only:
        print("[done] Scripts-only run finished.", flush=True)
        return

    # Step 2: Expressive audio via ElevenLabs eleven_v3
    api_key = load_elevenlabs_key()
    stats = TTSStats()
    comp_stats = synthesize_all_audio(
        out_dir=out_dir,
        paired=paired,
        multiturn=multiturn,
        tools=tools,
        api_key=api_key,
        stats=stats,
        max_workers=args.tts_workers,
    )

    # Step 3: Preserve/verify Text-Only IF Replay (4,000 examples)
    comp_stats["text_if_replay"] = run_text_if_component(out_dir)

    # Step 4: Verify all 1,220 FLAC files
    verification = verify_all_audio(out_dir)

    meta = {
        "dataset": "stage2b-english-callcenter",
        "sample_rate": SAMPLE_RATE,
        "format": "flac_mono_16k",
        "script_model": QWEN_MODEL_ID,
        "tts_model": ELEVENLABS_MODEL_ID,
        "tts_output_format": ELEVENLABS_OUTPUT_FORMAT,
        "train_voices": TRAIN_VOICES,
        "test_voices": TEST_VOICES,
        "domains": DOMAINS,
        "components": comp_stats,
        "audio_verification": verification,
        "tts_usage": stats.to_dict(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[done] Wrote meta.json:\n" + json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
