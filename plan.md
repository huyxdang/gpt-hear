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

### Design Rationale

#### Why Whisper-large-v3 over FastConformer
- **Training diversity:** Whisper-large-v3 was trained on ~5M hours of messy real-world web audio (podcasts, movies, interviews, accents, noise), whereas FastConformer was trained purely for speech-to-text (which encourages discarding pitch, tone, and emotion).
- **Proven in practice:** Open audio-LLMs (Qwen2-Audio, Ultravox, SALMONN) froze the Whisper encoder and achieved strong Speech Emotion Recognition alongside ASR.
- **Honest caveat:** Whisper is still ASR-trained at heart (not an emotion-only model like WavLM or Emotion2Vec). Stage 1 tests held-out CREMA-D emotion accuracy immediately so we verify emotion signal empirically before Stage 2.

#### Why 4x frame stacking (concatenation) instead of dropping or averaging
There are two ways to compress 4 audio frames into 1:
- **Dropping / averaging (lossy):** Keep 1 frame or average all 4 — loses fast details like sharp consonants or brief pitch spikes.
- **Concatenation / gluing side-by-side (zero dropped frames):**
  - Before: 4 separate tokens → `[chunk 1 (1,280)]`, `[chunk 2 (1,280)]`, `[chunk 3 (1,280)]`, `[chunk 4 (1,280)]`
  - After: 1 wider token → `[chunk 1 | chunk 2 | chunk 3 | chunk 4]` (`5,120` numbers total)
  - The 2-layer MLP (`LayerNorm → Linear(5120, 2560) → GELU → Linear(2560, 2560)`) then compresses those `5,120` numbers to Qwen's hidden size (`2,560`).

Qwen processes **4x fewer tokens** (less context used, faster attention, better multi-turn scaling), while every original Whisper frame still reaches the MLP so the network learns what to keep.

#### Why 12.5 Hz (80 ms per token)
- **Human speech timing:** A single speech sound (phoneme) lasts ~50–100 ms. At 50 Hz (20 ms), one sound is split into ~4 repetitive slices; at **12.5 Hz (80 ms)**, ~1 token ≈ 1 speech sound — fine enough for exact words and vocal tone without drowning Qwen. Much slower (e.g., 2–3 Hz) mashes multiple sounds together.
- **Clean division of Whisper's 50 Hz:** `50 ÷ 2 = 25 Hz` (still 250 tokens per 10s), `50 ÷ 4 = 12.5 Hz` (125 tokens per 10s — compact for multi-turn calls), `50 ÷ 8 = 6.25 Hz` (packs 10,240 dims into one token and risks blurring finer acoustic/emotion cues).
- **Battle-tested default:** FastConformer, Qwen3-Omni's AuT, and Kyutai's Moshi/Mimi all landed on 12.5 Hz (80 ms) for this same fidelity-vs-length balance.

#### Why Frame Stacking + 2-Layer MLP over other bridges

| Approach | How it works | Used by | Trade-off |
| --- | --- | --- | --- |
| 1. Single `nn.Linear` | Straight-line projection per frame | Previous `stage1.py` | Simplest, but too weak — already hit its ceiling in Stage 2. |
| 2. **Frame stacking + 2-layer MLP (chosen)** | Glue 4 frames → `Linear → GELU → Linear` | Ultravox, SLAM-ASR, LLaVA | Simple, trains reliably on modest data, keeps strict time order, and works chunk-by-chunk for future streaming. |
| 3. Strided Conv1d + MLP | Sliding convolution window overlapping neighboring frames | Qwen2-Audio, Conformer frontends | Very close to #2 (slightly smoother at chunk boundaries), with slightly trickier length/padding math. |
| 4. Q-Former / Cross-Attention | Mini-transformer with learnable query tokens summarizing the clip | SALMONN, Flamingo | Compresses aggressively, but needs much more data to train stably, can blur exact word order, and is awkward for live streaming. |

---

## Training Stages

### Stage 1 — Words + Emotion Alignment (`train/stage1_whisper.py`)
- **Trainable:** Projector only (Whisper-large-v3 encoder and Qwen3-4B frozen).
- **Data:**
  - **Speech-to-text:** LibriSpeech (`train-clean-100`, `dev-clean`, `test-clean`) on Modal volume `gpt-hear-librispeech`.
  - **Speech emotion recognition:** Public speech emotion data (CREMA-D / RAVDESS) with speaker-disjoint train/dev/test splits, prompting for the caller's emotion (`angry`, `sad`, `happy`, `neutral`, etc.).
- **Checkpoints & Metrics:** Save projector checkpoints to `gpt-hear-stage1-whisper-runs`. Track **both** LibriSpeech dev WER and held-out emotion accuracy at every evaluation step.
- **Training Infrastructure & Efficiency:**
  - **Default GPU (`A100-80GB`):** ~37% cheaper per hour than H100 (`~$2.50/hr` vs `~$3.95/hr`) with 80 GB VRAM for `batch_size=16`, reducing cost during volume I/O stalls (override anytime via `GPT_HEAR_GPU=H100!`).
  - **Local `/tmp` Whisper feature caching:** Caches each clip's trimmed `bfloat16` Whisper output to container NVMe on first pass (with an 8 GiB free-space guard), so oversampled clips, Epochs 2–3, and repeated dev evals skip frozen Whisper encoding completely.
  - **Mid-epoch checkpointing & resume:** Saves `latest.safetensors` and updates `best.safetensors` every `eval_every` (250 steps) with immediate Modal volume commits, plus `--resume-checkpoint` support so interruptions never lose progress.
  - **Per-example loss averaging:** Averages cross-entropy per clip during training so 2-token emotion labels get equal gradient weight alongside ~35-token ASR transcripts.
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
