# VibeVoice Studio — Technology Exploration Phase: CLOSED

> **Date:** Phase officially closed
>
> **Status:** Architecture final. No further technology evaluation for V2.

---

## Technologies Investigated and Resolved

| Technology | Verdict | Reason |
|-----------|---------|--------|
| NeMo (Parakeet/Canary) | ❌ Not viable | Linux-only (triton), no Hungarian |
| WhisperX / wav2vec2 alignment | ❌ Replaced | faster-whisper provides native word timestamps |
| faster-whisper (CTranslate2) | ✅ Adopted | 25x faster, native word timestamps, INT8, VAD filter |
| Gemma as audio reviewer | ❌ Rejected | Redundant with confidence scores, 8GB VRAM, high maintenance |
| Proportional segment splitting | ❌ Eliminated | Violates principle 1 (never modify ASR text) |

**No additional models or frameworks will be evaluated for V2.**

---

## Final Architecture

```
Audio
  ↓
faster-whisper (ASR + word timestamps + confidence + VAD)
  ↓
Pyannote 3.1 (speaker diarization — full audio)
  ↓
Conversation Builder (word-level speaker assignment + grouping)
  ↓
Conversation (single source of truth)
  ↓
UI / Export / History
```

**Two models. One core algorithm. One shared data model.**

---

## Two Remaining Validation Risks

### Risk 1: Gate 2 — Word-Level Speaker Attribution

**Question:** Can faster-whisper word timestamps + Pyannote speaker turns produce accurate word-level speaker attribution on real Hungarian recordings?

**Status:** Hypothesis. Must be validated before M2 implementation.

**Validation includes:** 2 speakers, 3 speakers, rapid changes, overlapping speech, Hungarian audio.

**If it fails:** Fall back to segment-level assignment (current V1 behavior, not a regression).

### Risk 2: Conversation Builder — Product Definition

**Question:** What are the deterministic rules for building a Conversation?

**Status:** Product definition needed before implementation.

**The rules (defined below) are product rules, not implementation details.**

---

## Conversation Builder Specification — Product Rules

> These rules define what the Conversation Builder MUST do. The implementation follows these rules — it does not define them.

### Rule 1: Words are never modified
The Conversation Builder must never change, correct, or rewrite any recognised word. If the ASR produced "heloo", the Conversation contains "heloo".

### Rule 2: Words are never reordered
Words appear in the Conversation in exactly the order the ASR produced them. No sorting, no grouping by speaker that would change chronological order within a speaker's turn.

### Rule 3: Every recognised word appears exactly once
No word is duplicated. No word is dropped. Every word that the ASR recognised is present in the Conversation exactly once.

### Rule 4: Speaker labels come exclusively from diarization
Speaker labels are assigned by matching word timestamps to Pyannote speaker turns. The Conversation Builder does not guess, infer, or predict speakers. If Pyannote did not attribute a speaker to a time region, the word has no speaker label.

### Rule 5: Chunk boundaries are never visible to the user
If the ASR split a sentence across two processing chunks, the Conversation Builder merges them. The user never sees chunk artifacts. The final Conversation looks as if it was produced in one continuous pass.

### Rule 6: Utterances preserve chronological order
Utterances (groups of consecutive same-speaker words) appear in the Conversation in chronological order. No utterance is moved, merged across time gaps, or reordered for readability.

### Rule 7: Every word belongs to exactly one utterance
Words are grouped into utterances by consecutive same-speaker attribution. Every word is in exactly one utterance. No word is orphaned. No word is in two utterances.

### Rule 8: Conversation generation must be deterministic
Running the same recording through the same pipeline twice must produce the same Conversation. No random behavior, no probabilistic grouping, no LLM-based decisions in the core pipeline.

---

## Architectural Guardrail

> **Long-term rule for the project:**

Whenever a new technology or model appears, ask one question first:

**"Does it replace an existing component, or does it simply add another one?"**

- If it **replaces** an existing component while **simplifying** the architecture → evaluate it.
- If it only **adds** another component → require a very strong product benefit before accepting the additional complexity.

This rule keeps the project maintainable over the long term.

---

## Remaining Roadmap

```
Gate 1 ✅ (faster-whisper validated — PASS)
  ↓
M1 ✅ (Conversation model + remediation — awaiting Windows validation)
  ↓
Gate 2 (word-level speaker attribution validation)
  ↓
Conversation Builder Specification (product rules document)
  ↓
M2 (Conversation Builder implementation)
  ↓
M3 (faster-whisper production migration)
  ↓
V2 Release
```

---

## Phase Closure

The technology exploration phase is officially closed.

The architecture is final. The product vision is clear. The responsibilities are clear.

The remaining work is **careful implementation, validation, and refinement** — not architectural research.

**Next action: User completes M1 manual validation on Windows.**
