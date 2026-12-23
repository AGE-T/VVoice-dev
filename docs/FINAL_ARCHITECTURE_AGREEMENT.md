# VibeVoice Studio — Final Architecture Agreement

> The technology exploration phase is complete. This document confirms the final architecture and roadmap.

---

## I Agree Completely

The vision document challenged a flawed assumption (proportional text splitting), the Gemma research eliminated unnecessary complexity (third heavyweight model), and the revised roadmap is cleaner than any previous version.

There is no remaining unnecessary complexity. There is one technical risk, which I describe below.

---

## Response to the 5 Adjustments

### 1. M2 renamed to "Conversation Builder"

**Agreed.** Fragment merging was an implementation detail, not a milestone purpose. The Conversation Builder's job is to take word timestamps + speaker turns and produce a clean Conversation. Fragment merging is one small rule inside it, not the headline.

### 2. Infrastructure separated from algorithm

**Agreed.** These are different problems:
- M3 (infrastructure): swap the ASR engine. No algorithmic change. The pipeline output is identical, just faster.
- M2 (algorithm): use word timestamps to assign speakers at word level. This is a new algorithm that depends on M3's output.

The dependency is: M3 must complete before M2 can be implemented (word timestamps come from faster-whisper). But they are conceptually independent and should be tracked separately.

### 3. Gate 2 introduced

**Agreed.** This is the most important addition. Word-level speaker attribution is a hypothesis — we have not proven it works on real multi-speaker Hungarian audio. Validating before implementing is the correct approach.

### 4. Conversation Builder rules

**Agreed.** These rules are the formal expression of principle 1 ("ASR is the single source of truth for text"). The Conversation Builder enriches (assigns speakers, groups words), never edits (no reordering, no insertion, no deletion).

### 5. Revised roadmap

**Agreed.** The flow is clean:

```
Gate 1 ✅ (faster-whisper validated)
  ↓
M1 ✅ (Conversation model + remediation, awaiting Windows validation)
  ↓
Gate 2 (word-level speaker attribution validation)
  ↓
M2 (Conversation Builder)
  ↓
M3 (faster-whisper production migration)
  ↓
V2 Release
```

---

## The One Technical Risk

There is one risk I must flag honestly:

### Risk: Gate 2 may reveal that word-level speaker attribution is less accurate than expected

**What we know:**
- faster-whisper provides word timestamps (984/984 words, validated in Gate 1)
- Pyannote provides speaker turns with start/end times
- The overlap between word timestamps and speaker turns determines speaker assignment

**What we don't know:**
- How accurate are faster-whisper's word timestamps on **rapid speaker changes**? If two speakers talk within 500ms of each other, do the word timestamps have enough precision to distinguish them?
- How does Pyannote handle **overlapping speech**? If both speakers talk simultaneously, Pyannote may assign both to the same turn, making word-level attribution impossible.
- How does this work on **Hungarian speech** specifically? We validated transcription quality (Gate 1), but not speaker attribution quality.

**Mitigation:**
- Gate 2 is designed to test exactly these scenarios before implementation
- If Gate 2 fails, we fall back to segment-level assignment (current V1 behavior) — the app still works, just with one speaker per segment
- The fallback is acceptable because it's the current behavior, not a regression

**Impact if risk materializes:**
- If word-level attribution works for 80% of cases but fails on rapid changes: acceptable — the Conversation Builder falls back to segment-level for ambiguous words
- If it fails completely: we keep segment-level assignment for V2, and revisit in V3 with a different approach (e.g., running Pyannote on word-level audio segments)

**This risk does not block implementation.** Gate 2 is specifically designed to surface it before we commit.

---

## Final Architecture Confirmation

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

### Properties

| Property | Status |
|----------|--------|
| ASR is single source of truth for text | ✅ |
| Pipeline only enriches (never modifies text) | ✅ |
| Processing chunks invisible to user | ✅ |
| Conversation is the root data model | ✅ |
| Live diarization documented as temporary | ✅ |
| No third heavyweight model | ✅ |
| No proportional text splitting | ✅ |
| Deterministic pipeline | ✅ |
| Low VRAM (~2.5GB for Whisper + Pyannote) | ✅ |
| Solo developer maintainable | ✅ |

### What was eliminated during the exploration phase

| Eliminated | Why |
|-----------|-----|
| Proportional segment splitting | Violates principle 1 (modifies ASR text) |
| Gemma as audio reviewer | Redundant with confidence scores, high VRAM, high maintenance |
| wav2vec2 alignment | faster-whisper provides native word timestamps |
| torchcodec workaround | faster-whisper doesn't use transformers pipeline |
| condition_on_prev_tokens tuning | faster-whisper handles this internally |
| Legacy ASR adapters (Qwen3, ARK, Fun-ASR, etc.) | Only Whisper + MOSS remain |

### What survived

| Survived | Why |
|----------|-----|
| faster-whisper | 25x faster, native word timestamps, VAD filter |
| Pyannote 3.1 | Best open-source diarization (11.2% DER) |
| Silero VAD | Used by faster-whisper internally, not separate stage |
| Conversation data model | Minimal, correct, future-proof |
| EnginePool | Caching is essential for responsiveness |
| 3-mode selector | Clean UX for batch transcription |
| Export engine | 7 formats, now with full metadata |

---

## Implementation is Now About Quality, Not Technology Selection

I agree completely with this assessment. The remaining work is:

1. **Validate M1 on Windows** (your manual test)
2. **Validate Gate 2** (word-level speaker attribution on real recordings)
3. **Implement M2** (Conversation Builder — ~40 lines of algorithm)
4. **Implement M3** (infrastructure swap — adapter + EnginePool + cleanup)

No new models. No new frameworks. No new dependencies. Just clean implementation of a well-understood architecture.

The architecture is final. I have no remaining objections or unresolved concerns.
