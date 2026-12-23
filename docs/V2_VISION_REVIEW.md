# V2 Roadmap Review — Vision-Driven

> **Methodology:** Review M2 and M3 against the V2 vision document. Ignore previous implementation assumptions. Challenge every decision.

---

## The 5 Architectural Principles (from vision)

1. ASR is the single source of truth for text. Never modify words.
2. Pipeline may only enrich (timestamps, speakers, confidence). Text unchanged.
3. Processing chunks are internal. Never exposed to user.
4. Conversation is the primary data model.
5. Live diarization is a product requirement (temporary workarounds allowed, but not permanent).

---

## M2: Segment Splitting — Review

### 1. Does this milestone directly support the V2 vision?

**Partially.** The vision says "natural and readable conversation output" (goal 3) and "reliable speaker diarization" (goal 2). Splitting segments at speaker boundaries does improve speaker attribution. But the proposed implementation (proportional text splitting) **violates principle 1**: "VibeVoice Studio must NEVER invent, rewrite, split or modify recognised words."

Proportional text splitting means we take the ASR text "I think we should go to the store" and arbitrarily cut it at word 3 because Pyannote says speaker B started at 60% through the segment. We are **modifying the ASR output** by splitting words across speakers without knowing which words belong to which speaker.

### 2. Are we solving a user problem or an implementation problem?

**Implementation problem.** The user's problem is "I can't see who said what." The root cause is that ASR produces 30-second segments with no speaker information, and we assign one speaker per segment. 

We are trying to solve this by splitting the ASR text. But the ASR text is a single unit — the ASR does not know about speakers. Splitting it is a heuristic that introduces errors.

**The user problem is:** "Assign the correct speaker to each part of the conversation."

**The root cause is:** We assign speakers at the segment level, not at the word level.

### 3. Is there a simpler implementation that achieves the same user value?

**Yes.** faster-whisper provides **word-level timestamps**. Every word has a start and end time. Pyannote provides speaker turns with start and end times. 

Instead of splitting segment text (which modifies ASR output), we can **assign speakers at the word level**:

```
For each word in the segment:
  Find the Pyannote speaker turn that overlaps most with the word's timestamp
  Assign that speaker to the word
```

Then, when building the Conversation, group consecutive words with the same speaker into sub-segments. This:
- ✅ Never modifies ASR text (words stay in original order)
- ✅ Assigns speakers based on acoustic data (word timestamps), not text heuristics
- ✅ Produces natural conversation segments (speaker changes at actual word boundaries)
- ✅ Is simpler than proportional text splitting (no word-count math)

**This requires faster-whisper (M3) for word timestamps.** With the current transformers Whisper, we don't have reliable word timestamps, so segment-level splitting is the only option — but it's a workaround, not the right solution.

### 4. Are we introducing unnecessary complexity?

**Yes.** Proportional text splitting is a heuristic that:
- Introduces text boundary errors
- Requires tuning (overlap threshold, word count ratio)
- Violates principle 1 (modifying ASR output)
- Will be replaced by word-level assignment in M3

Building this now means building code we will throw away.

### 5. Does the current design violate any architectural principles?

**Yes — principle 1:** "VibeVoice Studio must NEVER invent, rewrite, split or modify recognised words."

Proportional text splitting modifies the ASR output by arbitrarily dividing words between speakers. This is exactly what principle 1 prohibits.

---

## M2 Revised: Fragment Merging Only

**What to keep from M2:** Task 2.2 (Fragment Merging)

**What to remove from M2:** Task 2.1 (Segment Splitting with proportional text)

### Why keep Fragment Merging?

Fragment merging does NOT modify text. It merges two segments from the **same speaker** into one segment. The text is concatenated as-is, preserving the original ASR output. This is enrichment (grouping), not modification.

This directly supports principle 3: "Processing chunks are an internal implementation detail. They must never appear in the user experience."

When Whisper splits a sentence across two 30-second chunks, the user sees two fragments. Fragment merging fixes this by joining them back together. No text is modified — just concatenated.

### Why remove Segment Splitting?

Segment splitting with proportional text:
- Violates principle 1 (modifies ASR text)
- Will be replaced by word-level speaker assignment (M3)
- Introduces heuristic complexity that adds errors
- Is solving an implementation problem (segment-level assignment), not a user problem

**The right solution is word-level speaker assignment**, which becomes possible once faster-whisper provides word timestamps (M3).

---

## M3: faster-whisper Migration — Review

### 1. Does this milestone directly support the V2 vision?

**Yes — strongly.** faster-whisper directly supports:
- Goal 1 (transcription quality): same model, but VAD filter removes hallucinations
- Goal 4 (fast processing): 25x faster (validated in Phase 0)
- Goal 5 (simple architecture): eliminates alignment stage (simpler pipeline)
- Goal 6 (maintainability): less code, fewer dependencies

### 2. Are we solving a user problem or an implementation problem?

**User problem.** The user experiences:
- Slow transcription (minutes for a 10-minute file)
- Hallucinated text on silence/music
- Missing word timestamps in export

faster-whisper solves all three:
- 25x faster (0.04x RTF)
- Built-in VAD filter (skips silence)
- Native word timestamps (100% coverage, validated)

### 3. Is there a simpler implementation?

**No.** Replacing the ASR engine is the simplest way to get all three benefits. The alternative (keeping transformers Whisper + adding VAD + adding word timestamps separately) would be more complex and slower.

### 4. Are we introducing unnecessary complexity?

**No.** faster-whisper simplifies the pipeline:
- Removes wav2vec2 alignment stage (-1 stage, -300 lines)
- Removes torchcodec blocking hack (faster-whisper doesn't use transformers pipeline)
- Removes `ignore_warning`, `condition_on_prev_tokens`, `max_new_tokens` tuning
- Provides word timestamps natively (no extra model needed)

### 5. Does the current design violate any architectural principles?

**No.** faster-whisper:
- Is the ASR engine (principle 1: source of truth for text) ✓
- Provides enrichment data (word timestamps, confidence) without modifying text ✓
- Has built-in VAD (chunks are internal, principle 3) ✓
- Produces TranscriptSegments that flow into Conversation (principle 4) ✓

---

## M3 Addition: Word-Level Speaker Assignment

### The key insight

Once faster-whisper provides word timestamps, we can assign speakers at the **word level** instead of the segment level. This is the correct solution to the speaker attribution problem.

### How it works

```
1. faster-whisper produces segments with word-level timestamps:
   Segment [0:00-0:30]: words = [
     {text: "Hello", start: 0.5, end: 0.8},
     {text: "everyone", start: 0.8, end: 1.2},
     {text: "Hi", start: 1.5, end: 1.7},  ← Speaker B starts here
     {text: "John", start: 1.7, end: 2.0},
     ...
   ]

2. Pyannote produces speaker turns:
   Speaker A: [0:00-1.3]
   Speaker B: [1.4-2.5]
   Speaker A: [2.6-30.0]

3. For each word, find the speaker turn with maximum overlap:
   "Hello" [0.5-0.8] → Speaker A
   "everyone" [0.8-1.2] → Speaker A
   "Hi" [1.5-1.7] → Speaker B
   "John" [1.7-2.0] → Speaker B

4. Group consecutive words with the same speaker:
   Sub-segment 1: "Hello everyone" → Speaker A [0:00-1.2]
   Sub-segment 2: "Hi John" → Speaker B [1.4-2.0]
   Sub-segment 3: ... → Speaker A [2.6-...]
```

### Why this is better than segment splitting

| Aspect | Segment Splitting (M2 original) | Word-Level Assignment (M3 new) |
|--------|-------------------------------|-------------------------------|
| Text modification | ❌ Splits text proportionally (heuristic) | ✅ Never modifies text (words stay in order) |
| Speaker accuracy | ⚠️ Approximate (segment-level) | ✅ Precise (word-level) |
| Principle 1 compliance | ❌ Violates | ✅ Complies |
| Complexity | Medium (proportional math) | Low (simple overlap check per word) |
| Disposable code | Yes (replaced by word-level) | No (this IS the final solution) |

### Implementation

This should be added to `pyannote_speaker_engine.py` in the `diarize()` method, replacing the current segment-level assignment:

```python
def diarize(self, segments, audio, sample_rate, cancel):
    # ... existing Pyannote code produces speaker_turns ...
    
    new_segments = []
    for seg in segments:
        if not seg.words:
            # No word timestamps — fall back to segment-level assignment
            self._assign_segment_level(seg, speaker_turns)
            new_segments.append(seg)
            continue
        
        # Word-level assignment
        current_speaker = None
        current_words = []
        
        for word in seg.words:
            word_speaker = self._find_speaker_for_word(word, speaker_turns)
            
            if word_speaker != current_speaker:
                # Speaker changed — flush current group
                if current_words:
                    new_seg = TranscriptSegment(
                        text="".join(w["text"] for w in current_words).strip(),
                        start=current_words[0]["start"],
                        end=current_words[-1]["end"],
                        speaker=current_speaker,
                        words=current_words,
                        language=seg.language,
                        confidence=seg.confidence,
                    )
                    new_segments.append(new_seg)
                current_speaker = word_speaker
                current_words = [word]
            else:
                current_words.append(word)
        
        # Flush last group
        if current_words:
            new_seg = TranscriptSegment(
                text="".join(w["text"] for w in current_words).strip(),
                start=current_words[0]["start"],
                end=current_words[-1]["end"],
                speaker=current_speaker,
                words=current_words,
                language=seg.language,
                confidence=seg.confidence,
            )
            new_segments.append(new_seg)
    
    # Replace original segments with word-level assigned segments
    segments.clear()
    segments.extend(new_segments)
```

This is ~40 lines of code. No heuristics, no proportional math, no text modification. Just: "for each word, find the speaker; group consecutive same-speaker words."

### Fallback for V1 (transformers Whisper)

When `seg.words` is empty (transformers Whisper without alignment), fall back to the current segment-level assignment. This is a temporary workaround, not a permanent design.

---

## Revised Roadmap

### M2: Fragment Merging Only (30 min)

| Task | What | Why |
|------|------|-----|
| 2.1 | Fragment merging | Merge same-speaker fragments from chunk boundaries. Does NOT modify text. Supports principle 3 (chunks invisible to user). |
| ~~2.2~~ | ~~Segment splitting~~ | **REMOVED.** Violates principle 1. Replaced by word-level assignment in M3. |

**Effort:** 30 minutes (down from 1.5 hours)

### M3: faster-whisper + Word-Level Speaker Assignment (4h)

| Task | What | Why |
|------|------|-----|
| 3.1 | Add faster-whisper to EnginePool | 25x faster, native word timestamps |
| 3.2 | Remove wav2vec2 alignment | Simplifies pipeline (4 stages instead of 5) |
| 3.3 | Word-level speaker assignment | Correct speaker attribution at word level. Replaces segment splitting. Complies with principle 1. |
| 3.4 | Fragment merging (from M2) | Merge same-speaker fragments after word-level assignment |
| 3.5 | Update requirements + cleanup | Production dependencies |

**Effort:** 4 hours

### What changed

| Before | After |
|--------|-------|
| M2: Segment splitting (proportional text) + fragment merging (1.5h) | M2: Fragment merging only (0.5h) |
| M3: faster-whisper migration (2.5h) | M3: faster-whisper + word-level speaker assignment (4h) |
| **Total: 4h** | **Total: 4.5h** |

The total effort is almost the same, but:
- **No disposable code** (segment splitting is removed, not built then thrown away)
- **No principle violations** (text is never modified)
- **Better speaker accuracy** (word-level instead of segment-level)
- **Simpler architecture** (one correct solution instead of two approximate ones)

---

## Principle 5: Live Diarization

The vision states: "Live diarization is a product requirement. Temporary workarounds must never become permanent architectural decisions."

**Current state:** Live diarization is disabled (M1 Task 1.5). This is a temporary workaround.

**Path to live diarization in V2:**

1. **Batch mode** (M3): Word-level speaker assignment works on full audio. This is the correct solution for batch.
2. **Live mode**: Requires running Pyannote on each chunk, but with **global speaker reconciliation** (voice embedding caching). This is a V2.1 feature, not V2.0.
3. **The workaround** (disabled diarization) is documented as temporary. It does not become a permanent architectural decision — the code structure supports re-enabling it when global reconciliation is implemented.

**This complies with principle 5.** The workaround is explicitly temporary and documented.

---

## Final Answer to the 5 Questions

### For M2 (Fragment Merging Only)

1. **Supports V2 vision?** Yes — makes chunks invisible to user (principle 3)
2. **User or implementation problem?** User problem — fragmented sentences are unreadable
3. **Simpler implementation?** No — merging by speaker+gap is the simplest possible
4. **Unnecessary complexity?** No — 15 lines of code, no heuristics
5. **Violates principles?** No — text is concatenated, not modified

### For M3 (faster-whisper + Word-Level Speaker Assignment)

1. **Supports V2 vision?** Yes — goals 1, 2, 3, 4, 5, 6 all improved
2. **User or implementation problem?** User problem — slow, hallucinated, wrong speakers
3. **Simpler implementation?** No — replacing ASR engine is the simplest path to all benefits
4. **Unnecessary complexity?** No — removes alignment stage, removes hacks, simplifies pipeline
5. **Violates principles?** No — ASR is source of truth, pipeline only enriches, chunks are internal, Conversation is root

### What was removed and why

**Segment splitting (proportional text) — REMOVED**

- Violates principle 1: "NEVER invent, rewrite, split or modify recognised words"
- Solves an implementation problem (segment-level assignment), not a user problem
- Will be replaced by word-level assignment (the correct solution)
- Building it now means building disposable code

**This is the key change from the previous roadmap.** The previous plan accepted text modification as a "simplest viable solution." The vision document says this is not acceptable. The correct solution is word-level speaker assignment, which is only possible with faster-whisper's word timestamps.
