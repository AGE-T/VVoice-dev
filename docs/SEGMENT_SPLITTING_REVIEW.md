# Segment Splitting — Product Review

> **Question:** Can the proposed segment splitting handle real conversation scenarios?
>
> **Approach:** Review against 6 specific conversation situations. Identify what works, what doesn't, and what the simplest viable solution is.

---

## Current Implementation (V1, before M2)

### How speaker assignment works today

```
For each ASR segment (30s chunk):
  1. Find the Pyannote speaker turn with maximum temporal overlap
  2. Assign that speaker to the ENTIRE segment
  3. If no overlap: try midpoint matching
  4. If still no match: assign first speaker (arbitrary fallback)
```

**Key limitation:** One speaker per segment. If a 30-second segment contains 2 speakers, only the majority speaker is assigned. The other speaker's words are invisible.

---

## Scenario Analysis

### 1. A sentence interrupted by another speaker

**Example:**
```
Speaker A: "I think we should go to the—"
Speaker B: "No, let's stay home."
Speaker A: "—store, because we need milk."
```

**Can the proposed splitting handle this?**

**Partially.** The splitting will detect that the segment overlaps with 2 speaker turns and split it. But:

- The split happens at the **speaker turn boundary** (Pyannote's timestamp), not at the sentence boundary
- The text is split **proportionally by word count** (heuristic), not at the actual interruption point
- The result might be: `"I think we should go to the No"` (Speaker A) + `"let's stay home. store, because we need milk."` (Speaker B) — **wrong**

**Limitation:** We cannot know where the interruption happens in the text without word-level speaker assignment (which requires running Pyannote on word-level segments, not ASR segments).

**Simplest viable solution:** Split at the speaker turn boundary. Accept that the text split may not be perfect. The speaker labels will be correct even if the text boundary is approximate.

**Verdict:** ⚠️ Speaker labels correct, text boundary approximate

---

### 2. Speaker changes inside one ASR segment

**Example:**
```
[0:00-0:30] Speaker A talks for 10s, Speaker B talks for 20s
```

**Can the proposed splitting handle this?**

**Yes.** This is the primary use case. The segment [0:00-0:30] overlaps with 2 speaker turns. The split will create:
- Segment 1: [0:00-0:10] → Speaker A
- Segment 2: [0:10-0:30] → Speaker B

The text is split proportionally (e.g., 1/3 to Speaker A, 2/3 to Speaker B). This is a heuristic — the actual word boundary may differ from the time boundary — but it produces a natural-looking result for most cases.

**Verdict:** ✅ Works (heuristic text split)

---

### 3. Very short acknowledgements ("yes", "okay", "right")

**Example:**
```
Speaker A: "The report is due tomorrow."
Speaker B: "Right."
Speaker A: "So we need to finish it tonight."
```

**Can the proposed splitting handle this?**

**Only if Pyannote detects the short acknowledgement as a separate speaker turn.** Pyannote's minimum speech duration is ~250ms. A single "Right." is typically 300-500ms, so it should be detected.

However, the splitting heuristic requires each overlap to be **> 1 second** (the threshold in the roadmap). A 300ms acknowledgement would NOT trigger a split because the overlap is too short.

**Options:**
1. Lower the threshold to 0.3s — but this may cause over-splitting on noise
2. Keep 1s threshold — short acknowledgements are assigned to the majority speaker
3. Use a different threshold for short segments

**Simplest viable solution:** Keep the 1s threshold. Short acknowledgements will be assigned to the majority speaker of the segment. This is a known limitation but prevents over-splitting.

**Verdict:** ⚠️ Short acknowledgements (<1s) not split (assigned to majority speaker)

---

### 4. Overlapping speech

**Example:**
```
Speaker A: "I think—"
Speaker B: "—" (both talking at the same time)
Speaker A: "—we should go."
```

**Can the proposed splitting handle this?**

**No.** Pyannote can detect overlapping speech (it outputs overlapping speaker turns), but:
- The ASR segment contains mixed text from both speakers
- Splitting the text proportionally would produce gibberish
- There is no reliable way to separate mixed speech text without source separation (which is a different ML problem)

**Limitation:** Overlapping speech is an unsolved problem for cascaded pipelines. Even commercial systems (Otter, Fireflies) struggle with this.

**Simplest viable solution:** Assign the majority speaker to the overlapping segment. Accept that the text may contain mixed speech. This is a known limitation.

**Verdict:** ❌ Not handled (assigned to majority speaker, text may be mixed)

---

### 5. Sentence fragments created by chunk boundaries

**Example:**
```
Chunk 1 [0:00-0:30]: "I think we should go to the"
Chunk 2 [0:30-1:00]: "store because we need milk"
```

**Can the proposed splitting handle this?**

**This is handled by Task 2.2 (Fragment Merging), not Task 2.1 (Segment Splitting).**

Fragment merging checks:
- If segment N and N+1 have the **same speaker**
- AND the gap between them is **< 1 second**
- AND segment N doesn't end with punctuation
- → merge them into one segment

**This works for the simple case.** However:
- If the speaker changes between chunks, the fragments are NOT merged (correct behavior)
- If the chunk boundary splits mid-word, the merge will produce a space between the fragments (e.g., "to the" + "store" = "to the store" — correct)

**Verdict:** ✅ Handled by fragment merging (Task 2.2)

---

### 6. Long pauses inside a sentence

**Example:**
```
Speaker A: "I think we should... [5s pause] ...go to the store."
```

**Can the proposed splitting handle this?**

**Yes, but the result depends on Pyannote.** If Pyannote detects the pause as a silence gap (no speaker turn), the segment is NOT split (no speaker change). The segment keeps its single speaker label and full text.

If Pyannote detects the pause as a speaker turn boundary (e.g., the speaker "stops" and "starts" again), the segment would be split. But since it's the same speaker, fragment merging (Task 2.2) would merge them back together.

**Verdict:** ✅ Handled correctly (same speaker → not split, or split+merged back)

---

## Summary

| Scenario | Handled? | Quality | Limitation |
|----------|----------|---------|------------|
| 1. Sentence interrupted by another speaker | ⚠️ Partial | Speaker correct, text boundary approximate | Cannot find exact interruption point in text |
| 2. Speaker changes inside segment | ✅ Yes | Good | Text split is proportional, not exact |
| 3. Short acknowledgements (<1s) | ⚠️ Partial | Assigned to majority speaker | 1s threshold prevents over-splitting |
| 4. Overlapping speech | ❌ No | Assigned to majority speaker | Unsolved for cascaded pipelines |
| 5. Chunk boundary fragments | ✅ Yes | Good | Handled by fragment merging (Task 2.2) |
| 6. Long pauses inside sentence | ✅ Yes | Good | Same speaker → not split or merged back |

---

## Recommended Implementation

### Task 2.1: Segment Splitting (simplest viable)

**What it does:**
1. For each ASR segment, find all Pyannote speaker turns that overlap with it
2. If 2+ different speakers overlap, AND each overlap is > 1 second:
   - Split the segment at the speaker turn boundary
   - Assign proportional text by word count × duration ratio
3. If only 1 speaker overlaps (or overlaps < 1s): keep as-is

**What it does NOT do:**
- Word-level speaker assignment (would require running Pyannote per word)
- Overlapping speech separation (unsolved)
- Exact text boundary detection (would require forced alignment at word level)

### Task 2.2: Fragment Merging (simplest viable)

**What it does:**
1. After splitting, check consecutive segments
2. If same speaker + gap < 1s + no punctuation at end: merge text + timestamps

**What it does NOT do:**
- Sentence boundary detection (would require NLP)
- Punctuation refinement (would require LLM)

### What this produces

```
Before (V1):
  [0:00-0:30] Speaker A: "Hello everyone. Hi John, how are you? I'm good thanks. Let's start the meeting."

After (M2):
  [0:00-0:08] Speaker A: "Hello everyone."
  [0:08-0:12] Speaker B: "Hi John, how are you?"  ← was hidden in V1
  [0:12-0:30] Speaker A: "I'm good thanks. Let's start the meeting."
```

The text split at "Hi John" is approximate (proportional), not exact. But the speaker labels are correct, and the conversation is readable.

### Known limitations (documented, not fixed)

1. **Text boundary is approximate** — proportional split, not word-aligned
2. **Short acknowledgements (<1s)** — not split, assigned to majority speaker
3. **Overlapping speech** — not handled, assigned to majority speaker
4. **No sentence reconstruction** — fragments are merged by speaker+gap, not by NLP

These limitations are acceptable for V2. They can be improved in V3 with:
- Word-level speaker assignment (run Pyannote on word segments)
- Source separation (Demucs) for overlapping speech
- LLM-based sentence reconstruction

---

## Conclusion

The proposed M2 implementation is the **simplest viable solution** that:
- ✅ Correctly identifies speaker changes within segments
- ✅ Assigns correct speaker labels to split segments
- ✅ Merges fragments from chunk boundaries
- ⚠️ Approximates text boundaries (proportional, not exact)
- ❌ Does not handle overlapping speech (unsolved problem)

**This is sufficient for V2.** The conversation will be readable and natural-looking for the majority of cases. The limitations are documented and can be improved in future versions.

**Recommendation:** Proceed with M2 after M1 validation passes. The implementation is ~1.5 hours and addresses the user's primary complaint ("only 2 speakers detected, one speaker per segment").
