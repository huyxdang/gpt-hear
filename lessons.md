# Lessons Learned from `gpt-hear`

*A plain-English summary of everything we built, tested, broke, and discovered while teaching an LLM to hear — and how it shapes the next phases of [`mini-duplex`](https://github.com/huyxdang/mini-duplex) (Speak → Full-Duplex).*

---

## 1. Architecture: How an Audio Bridge Actually Works

- **Audio Encoder Choice Matters:**
  - Pure ASR encoders (like FastConformer) are trained to throw away vocal tone so they can transcribe cleanly.
  - `openai/whisper-large-v3` (trained on ~5M hours of real-world audio) keeps both exact words **and** enough vocal tone/emotion for `Qwen3-4B` to hit **4.09% WER** on LibriSpeech `test-clean` and **69.78%–70.05%** 6-class emotion accuracy on unseen CREMA-D actors (78.6% on `angry`).
- **4× Frame Stacking (`50 Hz → 12.5 Hz`) + 2-Layer GELU MLP is the Practical Sweet Spot:**
  - Whisper outputs 50 frames/sec (20 ms each) — way too long for multi-turn voice calls.
  - Gluing 4 consecutive frames side-by-side (`1,280 × 4 = 5,120` dims) drops zero acoustic detail while cutting sequence length 4× to **12.5 Hz (80 ms/token)** — roughly 1 human speech sound (phoneme) per token.
  - A single `nn.Linear` hits a capacity ceiling early; `LayerNorm → Linear → GELU → Linear` (`19.7M` params) trains stably on modest data, preserves strict time order, and works chunk-by-chunk for streaming.
  - **12.5 Hz** is also the exact frame rate of **Mimi** (`kyutai/mimi`), **Qwen3-TTS**, and **Qwen3-Omni**, which lines up hearing and speaking frame-for-frame for Phase 3 (Full-Duplex).

---

## 2. Training & Engineering Tricks That Paid Off

- **Per-Example Loss Averaging is Critical for Multi-Task Audio:**
  - Without it, 2-token emotion labels (`"angry<|im_end|>"`) get drowned out by ~35-token transcripts and ~100-token Q&A replies. Averaging loss per example before summing across the batch made Stage 1 & Stage 2 converge cleanly on both tasks simultaneously.
- **Local NVMe Whisper Feature Caching + `A100-80GB`:**
  - Caching frozen Whisper encoder outputs on `/tmp` NVMe doubled Epoch 2–3 throughput (`10.7 → 23.0 clips/s`), making `A100-80GB` faster and cheaper than H100 without caching.
  - Adding mid-epoch checkpointing (`every 250 steps`) + `--resume-checkpoint` saved hours when a cloud workspace paused mid-run.
- **15% Stage 1 Replay Completely Prevented Catastrophic Forgetting of Words & Emotion:**
  - Mixing `15%` LibriSpeech + CREMA-D replay into Stage 2a/2b kept WER at `4.41%–5.42%` and CREMA-D emotion at `68.2%–70.1%` even while adding Q&A, multi-turn calls, and spoken tool calling (`100%` exact accuracy on unseen voices).

---

## 3. Benchmarks Can Lie — Always Test Live on a Real Microphone

This was the **biggest lesson of the entire project**.

### What the offline numbers looked like (`Stage 2b · 83f009d81ad8/best`)
- LibriSpeech `test-clean`: **5.42% WER** ✅
- CREMA-D unseen actors: **68.16%** (`angry 78.6%`) ✅
- Spoken tool-calling (unseen voices): **100.0% (`30/30`), 100.0% valid JSON** ✅

### What actually happened on a live laptop microphone
1. **Weak real-world conversational hearing:** In open-ended live conversation, the model struggled to reliably understand casual, natural laptop-mic speech — even though it got ~5% WER on clean read audiobooks.
   - *Why:* Almost all of Stage 2a/2b conversational training was **synthetic TTS** (`VoiceAssistant-400K` + `1,220` synthetic call-center clips) + `100h` of clean studio audiobooks. It almost never practiced real, noisy, casual human speech.
2. **Poor real-mic emotion calibration:** Rarely predicted `neutral`, missed subtle sadness unless exaggerated, and defaulted normal laptop-mic speech to `fear` or `disgust`.
   - *Why:* CREMA-D is over-acted studio speech (`neutral` is only 14.6% of clips) with zero real-mic noise/reverb/gain augmentation. And 6 discrete emotions (`angry, disgust, fear, happy, neutral, sad`) are too coarse for real conversations (missing `frustrated`, `anxious`, `tired`, `confused`, `skeptical`, `grateful`, etc.).
3. **Emotion wasn't actually integrated into replies:**
   - *Why:* Paired tone-conditioned clips were only `600` synthetic support complaints drowned out by `10,000` neutral VoiceAssistant clips. Plus, our demo's 2-pass architecture only used Pass 1's emotion to color the UI orb and never conditioned Pass 2 on it.
   - *Fix if building from scratch:* Single-pass **Chain-of-Emotion** (`<emotion>...</emotion>` before replying), much higher ratio of real "same words, different tone" conversations, mic-realistic audio augmentation (reverb, background noise, bandpass, gain jitter), and evaluating on **SD-Eval (Emotion)** and **StyleTalk**.
4. **LoRA Overwrote Strict Instruction-Following (IFEval Regression):**
   - Stage 2a LoRA dropped VoiceBench IFEval from `42.0%` (frozen Qwen) to `11.0%`, and even gentler `r=8` LoRA + `4,000` text-only `smoltalk` replay in Stage 2b only moved it to `12.2%`. Text-only replay wasn't enough to stop spoken conversational LoRA from overriding strict formatting on bare audio prompts.

---

## 4. "Grafting" vs. Native Multimodal Pre-training

Testing **Voxtral Mini 3B** and **Gemma 3n E4B** side-by-side in our exact same demo UI (`demo/audio_arena.py`) made the difference unmistakable:

- **Grafting (`gpt-hear`)** bolts a frozen Ear (`Whisper`) onto a separate Text Brain (`Qwen3-4B`) using a small adapter on ~130 hours of mostly clean/synthetic audio. It's cheap (~2 hours on 1 GPU) and amazing for learning how every piece works, **but the Brain never grew up hearing real human voices**.
- **Native / Mid-Trained Audio Models (`Gemma 3n E4B`, `Voxtral Mini 3B`, `Qwen2.5-Omni`)** were trained on tens of thousands of hours of diverse, real human audio. Out of the box, they hear casual microphones, follow spoken instructions, and converse far more naturally than a 1-GPU graft.

---

## 5. Voice UX & Streaming TTS Findings

- **ElevenLabs** sounds great (`eleven_flash_v2_5`) but burns credits quickly on bulk data generation (`eleven_v3` exhausted 32k credits in 218 clips).
- **Qwen3-TTS 1.7B-CustomVoice** supports natural-language emotion/style instructions (`instruct=...`) — note that `0.6B-CustomVoice` does *not* support `instruct` — but without FlashAttention took ~5.8s/sentence on L4, which is too slow for live conversation.
- **Kokoro-82M (`af_heart`)** co-located on the same `L40S` hit **~0.50s end-to-end** warm latency (~12× faster, zero extra GPU), making it an awesome prototyping voice until we train our own streaming Talker.
- **Live voice UX details that matter:**
  - Always unlock browser `AudioContext` on a direct user gesture (`click`/`keydown`) and bypass Web Audio routing if suspended, or `<audio>` silently mutes.
  - Physical **push-to-talk `Space` keycap** + **minimalist calm orb** feels dramatically better than a busy smoky orb or click-to-toggle mic button.

---

## 6. Strategic Takeaway for `mini-duplex` (What's Next)

We achieved our learning goal with `gpt-hear` — we now understand the entire hearing stack from raw waveform to streaming inference. For building a genuinely great **Full-Duplex Call-Center model (`mini-duplex`)**:

1. **Stand on strong native-audio shoulders for Hearing:** Start from an open-weight native-audio backbone (`Gemma 3n E4B` or `Qwen2.5-Omni-7B`) that already hears real microphones reliably, and fine-tune it later for call-center tool calling, subtle emotion, and multilingual (`EN / ZH / VI`).
2. **Focus custom training compute on Phase 2 (Speak) & Phase 3 (Full-Duplex):** Teaching the model to emit **12.5 Hz streaming audio tokens** (e.g., Kyutai **Mimi** Talker) and handle real-time simultaneous listening + speaking, barge-in, and background delegation.
