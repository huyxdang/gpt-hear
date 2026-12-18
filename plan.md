# Phase 1 Plan: Call-Center Hearing

**North star:** A full-duplex voice model for call centers (Hear → Speak → Full-duplex).

**Phase 1 (`gpt-hear`) goal:** Teach `Qwen3-4B` to listen to a caller and understand **both**:
1. **What they said** (accurate words, intent, names, numbers).
2. **How they feel** (angry, frustrated, sad, happy, neutral).
3. **How to respond** (empathy and de-escalation when upset, warm/helpful when calm or happy), including across multiple turns of a call.

---

## Architecture

| Component | Previous (`train/stage1.py`) | Phase 1 Redesign | Why |
| --- | --- | --- | --- |
| **Audio Encoder ("Ears")** | FastConformer (pure ASR) | **Whisper-large-v3** encoder (frozen) | Trained on diverse real-world audio; preserves both words and tone/emotion. |
| **Audio Projector ("Bridge")** | Single `nn.Linear(512, 2560)` | **4x temporal downsampling (50 Hz → 12.5 Hz) + 2-layer MLP** | Matches text token density and provides enough capacity for words + tone. |
| **LLM ("Brain")** | `Qwen3-4B` frozen in Stage 1 & 2 | Frozen in **Stage 1**, **LoRA** in **Stage 2** | Lets Qwen adapt to tone and call-center responses without breaking the audio bridge. |

---

## Training Stages

### Stage 1 — Words + Emotion Alignment (`train/stage1_whisper.py`)
- **Trainable:** Projector only (Whisper-large-v3 encoder and Qwen3-4B frozen).
- **Data:**
  - **Speech-to-text:** LibriSpeech (`train-clean-100`, `dev-clean`, `test-clean`) on Modal volume `gpt-hear-librispeech`.
  - **Speech emotion recognition:** Public speech emotion data (CREMA-D / RAVDESS) with speaker-disjoint train/dev/test splits, prompting for the caller's emotion (`angry`, `sad`, `happy`, `neutral`, etc.).
- **Checkpoints & Metrics:** Save projector checkpoints to `gpt-hear-stage1-whisper-runs`. Track **both** LibriSpeech dev WER and held-out emotion accuracy at every evaluation step.
- **Exit criterion:** Low WER on LibriSpeech **and** strong held-out emotion accuracy (proving both words and emotion reach Qwen cleanly before Stage 2).

### Stage 2 — Call-Center Agent & Multi-Turn Conversation
- **Trainable:** Projector + Qwen3-4B LoRA (`r=16–32`).
- **Data mix:**
  1. **Emotion-aware call-center responses:** Emotional speech paired with tone-appropriate agent replies (e.g., MELD / IEMOCAP + call-center scenarios where the same complaint gets an empathetic/de-escalating reply when spoken angrily vs. a standard reply when spoken calmly).
  2. **General spoken Q&A:** VoiceAssistant-400K subset to preserve general instruction following.
  3. **Multi-turn calls:** 2–4 turn dialogues (`[caller audio → agent reply → caller audio → agent reply]`) so earlier spoken turns work reliably in context.
  4. **Stage 1 replay (~15%):** Mix of LibriSpeech ASR + emotion classification to prevent catastrophic forgetting.

---

## How We Define "Good"

1. **Word fidelity (ASR):** LibriSpeech `test-clean` WER stays low after Stage 2 (no forgetting).
2. **Emotion recognition:** ≥70–80% accuracy on held-out emotional speech (`angry / sad / happy / neutral`).
3. **Call-center tone test (the real bar):**
   - **Automated:** 30–50 paired customer complaints (same words, different tone) graded on *(a)* solving the request and *(b)* matching the caller's emotion.
   - **Live test in `demo/app.py`:** Say the same complaint calmly vs. angrily, then follow up on turn 2 — the reply should clearly adapt to how you sound.

*(Earlier Stage 1/2 VoiceBench IFEval and Big Bench Audio baselines remain archived in [eval/baselines.md](eval/baselines.md) and [EXPERIMENTS.md](EXPERIMENTS.md).)*
