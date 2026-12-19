# Phase 1 Plan: Call-Center Hearing

**North star:** A full-duplex voice model for call centers (Hear → Speak → Full-duplex). See [AGENTS.md](AGENTS.md) for the full project criteria:
- **Emotion & tone awareness** (angry, sad, fearful, happy, neutral) across multi-turn calls
- **Instruction-following** (obeying policies & constraints without LoRA regression)
- **Tool-calling** (basic support APIs from spoken requests)
- **Very low latency** (12.5 Hz audio, streaming tokens, streaming TTS)
- **Multilingual** — **English, Chinese, and Vietnamese** (natively supported by both `Whisper-large-v3` and `Qwen3-4B`)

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

### Stage 1 — Words + Emotion Alignment (`train/stage1_whisper.py`) · ✅ Completed
- **Result (`4929f70165eb/best.safetensors`):** `4.09%` WER on LibriSpeech `test-clean` (`2,620` clips) and `69.78%` (`69.99%` macro) on speaker-disjoint CREMA-D `test` (`738` clips, `78.6%` on `angry`). Full log in [EXPERIMENTS.md](EXPERIMENTS.md).
- **Trainable:** Projector only (Whisper-large-v3 encoder and Qwen3-4B frozen).
- **Data:**
  - **Speech-to-text:** LibriSpeech (`train-clean-100`, `dev-clean`, `test-clean`) on Modal volume `gpt-hear-librispeech`.
  - **Speech emotion recognition:** CREMA-D (`cfahlgren1/crema-d`) with speaker-disjoint 80/10/10 (`73 / 9 / 9` actors) splits on `gpt-hear-emotion-data`, prompting for the caller's emotion (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`).
- **Checkpoints & Metrics:** Save projector checkpoints to `gpt-hear-stage1-whisper-runs`. Track **both** LibriSpeech dev WER and held-out emotion accuracy at every evaluation step.
- **Training Infrastructure & Efficiency:**
  - **Default GPU (`A100-80GB`):** ~37% cheaper per hour than H100 (`~$2.50/hr` vs `~$3.95/hr`) with 80 GB VRAM for `batch_size=16`, reducing cost during volume I/O stalls (override anytime via `GPT_HEAR_GPU=H100!`).
  - **Local `/tmp` Whisper feature caching:** Caches each clip's trimmed `bfloat16` Whisper output to container NVMe on first pass (with an 8 GiB free-space guard), so oversampled clips, Epochs 2–3, and repeated dev evals skip frozen Whisper encoding completely.
  - **Mid-epoch checkpointing & resume:** Saves `latest.safetensors` and updates `best.safetensors` every `eval_every` (250 steps) with immediate Modal volume commits, plus `--resume-checkpoint` support so interruptions never lose progress.
  - **Per-example loss averaging:** Averages cross-entropy per clip during training so 2-token emotion labels get equal gradient weight alongside ~35-token ASR transcripts.
- **Exit criterion:** Low WER on LibriSpeech (`≤ 8%`) **and** strong held-out emotion accuracy (`≥ 70%`) — **passed**.

### Stage 2a — Spoken Q&A + LoRA Baseline (`train/stage2_whisper.py`)
Isolates the **Whisper + 4x MLP + Qwen3-4B LoRA + Stage 1 replay** upgrade on existing data before introducing synthetic call-center data.
- **Trainable:**
  - Audio projector initialized from `4929f70165eb/best.safetensors` (gentle LR `5e-5` to preserve Stage 1 alignment).
  - **Qwen3-4B LoRA** (`r=16, alpha=32` on attention + MLP projections, `lr=2e-4`).
  - Whisper-large-v3 stays frozen with `/tmp` feature caching.
- **Data mix (zero new data prep — all already on Modal volumes):**
  1. **General spoken Q&A (~85%):** Existing `30,000`-clip VoiceAssistant-400K subset (`gpt-hear-stage2-data`).
  2. **Stage 1 replay (~15%):** Mix of LibriSpeech ASR + CREMA-D emotion (`gpt-hear-librispeech` + `gpt-hear-emotion-data`) to prevent catastrophic forgetting.
- **Exit criteria (apples-to-apples vs. prior baselines):**
  1. **No forgetting:** LibriSpeech `test-clean` WER stays `≤ 6%` and CREMA-D `test` emotion stays `≥ 65–70%`.
  2. **VoiceBench IFEval (345 prompts):** Beat prior Stage 2 direct-audio (`42.0%` strict) and target beating the ASR→Qwen cascade (`63%`), approaching typed Qwen (`77.4%`).

### Stage 2b — Call-Center Emotion + Multi-Turn Specialization
Specializes the Stage 2a checkpoint into an empathetic, multi-turn call-center agent with spoken-friendly outputs ready for streaming TTS.
- **Trainable:** Fine-tune projector + Qwen3-4B LoRA starting from the best Stage 2a checkpoint.
- **Data mix:**
  1. **Paired call-center dialogues (~2,000–3,000 clips):** Realistic customer-service scenarios (billing, refunds, outages, cancellations — single-turn and 2–3 turn follow-ups) voiced with expressive TTS in **paired tones** (exact same complaint spoken angrily/upset vs. calmly). Agent replies are **spoken-friendly** (concise, natural sentences, no markdown/bullets) and adapt tone (de-escalation/empathy when upset vs. warm/direct when calm).
  2. **Real spontaneous emotional dialogue:** MELD (multi-turn conversational speech with natural emotion and noise).
  3. **General Q&A + Stage 1 replay:** Slice of VoiceAssistant-400K + LibriSpeech ASR + CREMA-D emotion to prevent forgetting.
  4. **Multi-turn loss:** Loss computed on every agent turn in 2–4 turn calls (`[caller audio 1 → agent reply 1 → caller audio 2 → agent reply 2]`).
- **Exit criteria:**
  1. **Paired call-center tone test:** 40–60 held-out paired complaints (unseen scenarios & voices) graded on *(a)* solving the issue and *(b)* adapting tone to the caller's emotion.
  2. **Multi-turn check:** Turn 2 accurately references earlier spoken turns.
  3. **No forgetting:** WER, CREMA-D emotion, and VoiceBench remain strong.

### Phase 2 Bridge — Streaming TTS + Live Call Demo (`demo/app.py`)
- Stream Qwen3-4B's spoken-friendly text output clause-by-clause into a **streaming TTS** model so `demo/app.py` supports low-latency, multi-turn voice-to-voice call-center testing.

---

## Final Evaluation Suite (How We Define "Good")

At the end of Phase 1 (after Stage 2b), we evaluate the final checkpoint across **five complementary gates** plus a live voice-to-voice call test:

| # | Benchmark | Split / Size | What it tests | Prior Baseline | Target Bar |
| --- | --- | --- | --- | --- | --- |
| 1 | **LibriSpeech ASR** | `test-clean` (`2,620` clips) | Word fidelity (no forgetting) | Stage 1 Whisper: `4.09%` WER *(old Stage 2 collapsed to `71.9%` on Web of Lies)* | **≤ 6% WER** |
| 2 | **CREMA-D Emotion** | `test` (`738` clips, `9` unseen actors) | Vocal emotion recognition (no forgetting) | Stage 1 Whisper: `69.78%` (`69.99%` macro; random `16.7%`) | **≥ 65–70% acc** |
| 3 | **VoiceBench IFEval** | Expanded (`345` prompts, strict rules + Luna) | General spoken instruction following | Old Stage 2: `42.0%` strict · ASR→Qwen cascade: `63%` · Typed Qwen: `77.4%` | **> 63% strict** *(beat cascade, approach typed Qwen)* |
| 4 | **Big Bench Audio** | Expanded (`200` prompts, answer match + Luna) | Multi-step spoken reasoning & entity fidelity | Old Stage 2: `30.5%` · Typed Qwen: `58.0%` | **≥ 45–50%** *(beat old Stage 2 & cascade)* |
| 5 | **Call-Center Tone & Multi-Turn Test** *(custom)* | `40–60` paired complaints (unseen scenarios/voices) + `15` multi-turn follow-ups | Solving customer requests, adapting tone to angry/sad vs. calm versions of the *same words*, and remembering earlier spoken turns | None yet *(new)* | **High task resolution + clear tone shift** between angry vs. calm pairs |
| 6 | **Live Voice-to-Voice Call (`demo/app.py` + Streaming TTS)** | Interactive mic test | End-to-end latency, natural spoken replies (no markdown), multi-turn memory, and real-time empathy | Text-only Stage 1 demo | Feels like a real empathetic rep across 3+ turns |

### Why Each Benchmark Is Included
- **LibriSpeech `test-clean` (ASR WER):** Catches word/name forgetting (old Stage 2 collapsed to `71.9%` WER after Q&A training).
- **CREMA-D `test` (Unseen-speaker Emotion):** Actors speak the exact same sentences in 6 emotions so the model cannot cheat from text; proves vocal tone survives Stage 2.
- **VoiceBench IFEval (`345` prompts):** Tests strict spoken instruction/constraint following with apples-to-apples baselines (old Stage 2 `42%`, ASR→Qwen cascade `63%`, typed Qwen `77.4%`).
- **Big Bench Audio (`200` prompts):** Tests whether exact numbers, names, and multi-step spoken reasoning survive through the audio bridge.
- **Custom Call-Center Tone & Multi-Turn Test:** Public benchmarks don't measure empathy or multi-turn calls; paired angry/sad vs. calm complaints + Turn-2 follow-ups directly test our core product goal.
- **Live Voice-to-Voice Call (`demo/app.py` + Streaming TTS):** Catches real-world mic noise, accents, TTS phrasing issues, and conversational latency that automated metrics miss.

*(Earlier Stage 1/2 FastConformer baselines remain archived in [eval/baselines.md](eval/baselines.md) and [EXPERIMENTS.md](EXPERIMENTS.md).)*
