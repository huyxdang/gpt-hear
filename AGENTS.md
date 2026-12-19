# AGENTS.md — gpt-hear

## Scope & North Star
`gpt-hear` is the **hearing sub-project** of [`huyxdang/mini-duplex`](https://github.com/huyxdang/mini-duplex), teaching `Qwen3-4B` (with frozen `Whisper-large-v3` + 4x frame-stacking MLP) to hear speech cleanly for a real-time **call-center voice agent**.

`gpt-hear` applies all four call-center principles alongside emotion-aware hearing:
1. **Emotion & Tone Awareness:** Hear both *what* the caller said and *how* they feel (`angry`, `sad`, `fear`, `happy`, `neutral`, `disgust`) and adapt response tone across multi-turn calls.
2. **Instruction-Following:** Strictly obey system prompts, policies, and constraints (protect Qwen's native instruction-following with text replay and gentle LoRA).
3. **Tool-Calling:** Reliably emit structured tool/API calls (e.g., order lookup, refund, cancellation, escalation) directly from spoken requests.
4. **Very Low Latency:** Compact `12.5 Hz` audio tokens, merged LoRA (`merge_and_unload`), live token streaming, and streaming TTS output.
5. **Multilingual (`EN`, `ZH`, `VI`):** Understand, transcribe, and respond naturally in **English, Chinese, and Vietnamese** (natively supported by both `Whisper-large-v3` and `Qwen3-4B`).

---

## Working Rules for Agents in This Repo
- **Log every experiment:** Follow the `log-experiments` skill and record every training run, smoke test, stopped/failed run, and benchmark evaluation in [EXPERIMENTS.md](EXPERIMENTS.md), backing up run `config.json` snapshots under `eval/experiment-results/`.
- **Keep [plan.md](plan.md) current:** Record architectural rationales, stage exit criteria, and benchmark choices whenever the plan evolves.
- **Preserve working baselines:** Do not overwrite prior stage scripts (`train/stage1.py`, `train/stage2.py`, `train/stage1_whisper.py`, `train/stage2_whisper.py`) when introducing new stages or ablations.
- **Never commit secrets or local scratch logs:** Keep `.env` and `misc/*dashboard*` out of Git unless explicitly requested.
