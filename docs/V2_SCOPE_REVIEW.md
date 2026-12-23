# VibeVoice Studio — V2 Architecture Review (Scope-Aware)

> **Context:** The project vision has been clarified. VibeVoice Studio is a **simple offline Windows desktop app** maintained by **one developer**. It is NOT a cloud platform, enterprise framework, or distributed system.
>
> **Task:** Review the proposed V2 architecture against this vision. Strip out over-engineering. Keep only what provides clear value for a small desktop app.

---

## The Filter

Every proposed V2 element must pass this test:

> **Does this improve transcription quality, improve maintainability, simplify the code, improve UX, or enable a planned future feature — for a one-developer offline desktop app?**

If not, it's over-engineering. Cut it.

---

## Review of V2 Proposals

### faster-whisper (CTranslate2) — ✅ KEEP

| Criterion | Pass? |
|-----------|-------|
| Improves transcription quality? | ⚠️ Same text quality, but better word timestamps |
| Improves maintainability? | ✅ Simpler API, no alignment stage needed |
| Simplifies the code? | ✅ Removes wav2vec2 alignment entirely |
| Improves UX? | ✅ 4x faster, 50% less VRAM |
| Enables future feature? | ✅ VAD-based chunking, streaming-ready |

**Verdict: KEEP.** This is the single highest-value change. 4x speed + native word timestamps + alignment removal = less code, faster, simpler.

**But:** Validate word timestamp quality on Hungarian before removing alignment (Gate 1 from review response).

---

### Conversation Data Model — 🟡 SIMPLIFY

**Original proposal:**
```
Conversation
├── metadata
├── speakers: list[Speaker]
├── turns: list[Turn]
├── sentences: list[Sentence]
│   └── words: list[Word]
└── full_text
```

**Problem:** This is 5 classes with relationships. For a one-developer desktop app, this is over-engineered. The `Turn` and `Speaker` classes add complexity without clear value.

**Simplified model:**
```python
@dataclass
class TranscriptSegment:
    text: str
    start: float
    end: float
    speaker: Optional[str] = None
    words: list[dict] = field(default_factory=list)  # {text, start, end, confidence}
    language: Optional[str] = None
    confidence: Optional[float] = None
```

**What I kept:**
- ✅ `words` field (word-level timestamps — needed for SRT/JSON export)
- ✅ `confidence` field (from faster-whisper — useful for quality display)

**What I cut:**
- ❌ `Conversation` class — the `Transcript` dataclass is sufficient
- ❌ `Speaker` class — a string ("Speaker 1") is enough; we don't need embedding caching
- ❌ `Turn` class — Pyannote's diarization output is consumed internally, not stored as a separate object
- ❌ `Sentence` class — `TranscriptSegment` IS a sentence after the Segment Rebuilder runs

**Verdict: SIMPLIFY.** Keep the flat `TranscriptSegment` model, add `words` and `confidence` fields. Don't build a conversation object graph.

---

### Segment Rebuilder (split at speaker boundaries) — ✅ KEEP

| Criterion | Pass? |
|-----------|-------|
| Improves transcription quality? | ✅ Better speaker assignment |
| Improves maintainability? | ✅ One clear transformation |
| Simplifies the code? | ⚠️ Adds a stage, but simplifies output |
| Improves UX? | ✅ More accurate speaker labels |
| Enables future feature? | ✅ Foundation for conversation reconstruction |

**Verdict: KEEP.** This directly fixes the "one speaker per 30s segment" problem. Simple, high-value.

**Simplified implementation:** Don't create a new `SegmentRebuilder` class. Just add a `_split_at_speaker_boundaries()` function in the Pyannote engine's `diarize()` method. One function, ~30 lines, no new class.

---

### Conversation Reconstructor — 🔴 CUT (for now)

**Original proposal:** A dedicated stage that merges sentence fragments across chunk boundaries, detects sentence boundaries, and produces a readable conversation flow.

**Problem:** This is a complex heuristic component (sentence boundary detection, cross-chunk merging, punctuation analysis). For a one-developer app, this is:
- High implementation effort (~4 hours)
- High maintenance burden (edge cases, tuning)
- Low measurable value (the text is already readable; it's just fragmented at chunk boundaries)

**What to do instead:**
1. Fix the root cause: faster-whisper with `condition_on_prev_tokens=True` already produces coherent text at chunk boundaries
2. If sentences are still split, add a simple post-processing function: merge consecutive segments with the same speaker if the first doesn't end with punctuation. ~15 lines, not a separate stage.

**Verdict: CUT.** Don't build a Conversation Reconstructor stage. Add a simple `_merge_fragments()` utility function if needed after testing.

---

### LLM Integration Module — 🔴 CUT (for V2)

**Original proposal:** Optional LLM module for transcript refinement, summarization, topic detection.

**Problem:** 
- Adds a major dependency (Ollama/llama.cpp)
- Adds significant complexity (prompt engineering, JSON I/O, error handling)
- Non-deterministic output (hard to test)
- Low value for the core use case (transcription, not summarization)

**What to do instead:**
- Users who want LLM refinement can use the JSON export with any external LLM tool
- If demand exists later, add as a V3 feature

**Verdict: CUT.** Not needed for V2. The core value is transcription quality, not AI post-processing.

---

### Confidence Scoring — 🟡 DEFER

**Original proposal:** Capture word-level confidence from faster-whisper, propagate to sentence and conversation level.

**Problem:** faster-whisper provides logprobs, but displaying them usefully requires UI work (color coding, thresholds, filtering). For a one-developer app, this is polish, not core value.

**What to do instead:**
- Capture confidence in the `TranscriptSegment.confidence` field (1 line)
- Don't build UI for it yet
- If users request it, add a simple "low-confidence highlight" toggle later

**Verdict: DEFER.** Capture the data (cheap), don't build the UI (expensive).

---

### Plugin Architecture — 🔴 CUT

**Original proposal:** Plugin system for intelligence modules (LLM, topic detection, summarization).

**Problem:** A plugin system is enterprise-grade over-engineering for a desktop app with one developer. There's no plugin ecosystem, no third-party developers, no need for dynamic loading.

**What to do instead:** Just write functions. If a feature is optional, gate it behind a settings toggle. No plugin framework needed.

**Verdict: CUT.** Use simple functions and settings toggles.

---

### Validation Gates — ✅ KEEP (simplified)

**Original proposal:** 7 acceptance criteria with formal measurement protocols.

**Simplified:** Keep only the criteria that directly affect the user:

| Gate | What to check | How |
|------|--------------|-----|
| **Gate 1** | faster-whisper word timestamps on Hungarian | Visual inspection of SRT export on 2 test files |
| **Gate 2** | faster-whisper is actually faster | Time a 10-min file with both engines |
| **Gate 3** | Speaker labels are correct | Listen to a 3-speaker file, check labels |

**Verdict: KEEP (simplified).** 3 practical checks, not 7 formal metrics.

---

### Essential Remediation Items — ✅ KEEP (8 items)

From the remediation plan, the 8 "essential" items (P0-1, P0-2, P0-3, P0-5, P1-5, P2-1, P2-3, P2-4, P2-5) all pass the filter:

| Item | Why it passes |
|------|--------------|
| Fix `end=0.0` | Correctness bug — must fix |
| Preserve `words`/`language` | Data loss — must fix |
| Reconstruct for export | Data loss — must fix |
| Disable live diarization | Produces wrong output — must fix |
| `full_text_with_speakers` | UX improvement |
| Timestamp assertions | Maintainability (catch bugs early) |
| Speaker diagnostics | Maintainability (debugging) |
| Consistency checks | Maintainability (catch bugs early) |
| Zero-duration fallback | Correctness safety net |

**Verdict: KEEP ALL.** These are bug fixes and safety nets. No over-engineering here.

---

## What Survives the Filter

### V2 Core (implement)

| Component | Effort | Why |
|-----------|--------|-----|
| **faster-whisper adapter** | 4h | 4x faster, native word timestamps, removes alignment |
| **Remove wav2vec2 alignment** | 1h | Simplifies code (conditional on Gate 1) |
| **Segment splitting in Pyannote** | 1h | Better speaker assignment |
| **Essential remediation (8 items)** | 2.5h | Bug fixes, data loss prevention |
| **Add `words`/`confidence` to TranscriptSegment** | 0.5h | Data preservation |
| **Simple fragment merging** | 0.5h | Better readability (if needed after testing) |

**Total: ~9.5 hours**

### V2 Optional (defer to V3 if requested)

| Component | Why deferred |
|-----------|-------------|
| Conversation Reconstructor | Over-engineered for V2; simple merging is enough |
| LLM module | Not core to transcription; users can use external tools |
| Confidence UI | Polish, not core; data captured for future use |
| Plugin architecture | No ecosystem; use functions + settings |

---

## Simplified V2 Architecture

```
Audio File
    ↓
[Preprocessor] librosa (unchanged)
    ↓
[VAD] Silero VAD (unchanged — still informational for now)
    ↓
[ASR] faster-whisper (NEW — 4x faster, native word timestamps)
    ↓
[Speaker] Pyannote 3.1 (unchanged + segment splitting)
    ↓
[Simple Merge] (NEW — merge same-speaker fragments, ~15 lines)
    ↓
[Transcript] (unchanged structure + words/confidence fields)
    ↓
[UI] (unchanged + words/language preserved)
    ↓
[Export] (unchanged + words/language in JSON)
```

**Stages: 5 → 4** (removed alignment, added simple merge)

**New code: ~200 lines** (faster-whisper adapter + segment splitting + fragment merge + field additions)

**Removed code: ~300 lines** (wav2vec2 alignment engine + its adapter + EnginePool integration)

**Net: -100 lines** (simpler codebase)

---

## Revised Roadmap

```
V1.1 (now, 3h):
  ├── Essential remediation (8 items)
  └── Add words/confidence fields to TranscriptSegment

V1.2 (2 days, 6h):
  ├── faster-whisper adapter (prototype)
  ├── Validate on Hungarian (Gate 1-3)
  └── cuBLAS/cuDNN Windows setup

V2.0 (3 days, 10h):
  ├── faster-whisper migration (production)
  ├── Remove wav2vec2 alignment (if Gate 1 passes)
  ├── Segment splitting in Pyannote
  ├── Simple fragment merging
  └── Testing

V2.1 (future, on demand):
  ├── Confidence UI (if users request)
  ├── Conversation reconstruction (if needed)
  └── LLM module (if requested)
```

**Total V2: ~19 hours (3 days)** — down from 50 hours (2.5 weeks)

---

## What This Means

The original V2 proposal was over-engineered for a one-developer desktop app. By cutting the Conversation data model, Conversation Reconstructor, LLM module, and plugin architecture, we:

- **Reduce effort by 60%** (50h → 19h)
- **Reduce codebase complexity** (net -100 lines)
- **Keep all quality improvements** (4x speed, native word timestamps, better speaker assignment)
- **Keep all bug fixes** (8 essential remediation items)
- **Preserve future extensibility** (fields are captured, stages can be added later)

The result is a V2 that is **simpler than V1** (fewer stages, less code) while being **significantly better** (4x faster, accurate word timestamps, correct speaker assignment).

---

## The One Thing That Matters Most

If you only do ONE thing in V2:

**Replace transformers Whisper with faster-whisper.**

This single change:
- Makes the app 4x faster
- Provides native word timestamps (eliminates the broken alignment stage)
- Halves VRAM usage
- Simplifies the codebase (removes ~300 lines of alignment code)
- Is the foundation for all other improvements

Everything else (segment splitting, fragment merging, field additions) is secondary polish that can be done incrementally.
