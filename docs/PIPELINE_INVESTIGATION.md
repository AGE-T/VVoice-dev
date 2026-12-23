# VibeVoice Studio — Pipeline Investigation Report

> **Senior Speech AI Architect & QA Engineer Investigation**
> 
> **Methodology:** All findings are derived exclusively from reading the current source code. No code was modified. No guesses are made. Where something cannot be proven from the implementation, it is explicitly stated.

---

## PART 1 — Current Pipeline: Complete Processing Chain

The pipeline is defined in `pipeline/pipeline.py` as a sequential orchestrator. Below is each stage, traced from source code.

### Stage 0: Audio Loading (Pipeline Worker, NOT Pipeline Orchestrator)

**File:** `ui/pages/pipeline_worker.py`, line 175

```python
audio, sr = AudioPreprocessor.load_file(filepath)
```

**File:** `pipeline/preprocessor.py`, lines 58-74

```python
def load_file(path, target_sr=16000):
    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    max_val = np.abs(audio).max()
    if max_val > 0:
        audio = audio / max_val
    return audio, target_sr
```

| Aspect | Value |
|--------|-------|
| Input object | File path (string) |
| Output object | `(np.ndarray float32, int)` — mono, 16kHz, peak-normalized to [-1, 1] |
| Modified object | N/A (new array created) |
| Copy or in-place | New array |
| Information added | Sample rate fixed to 16000, mono mixdown, peak normalization |
| Information lost | Original sample rate, stereo/multi-channel info, original amplitude relationships |

**Key finding:** The `AudioPreprocessor.process()` static method exists (lines 16-56) but is **never called** by the pipeline worker. Only `load_file()` is used.

---

### Stage 1: VAD (Voice Activity Detection)

**File:** `pipeline/pipeline.py`, line 108

```python
speech_segments = time_stage(STAGE_VAD, self.vad.detect, audio, sample_rate, cancel)
```

**File:** `pipeline/adapters/silero_vad_engine.py`, lines 113-171

| Aspect | Value |
|--------|-------|
| Input object | Full audio `np.ndarray` (N,) float32, 16kHz |
| Output object | `list[tuple[float, float]]` — list of (start_sec, end_sec) |
| Modified object | None (audio is read-only) |
| Copy or in-place | New list |
| Information added | Speech segment boundaries |
| Information lost | None |

**CRITICAL FINDING — VAD output is NOT used to slice audio for ASR:**

`pipeline.py` line 124:
```python
segments = time_stage(STAGE_ASR, self.asr.transcribe, audio, sample_rate, options, cancel)
```

The `audio` variable passed to ASR is the **full audio array**, not VAD-segmented slices. The VAD output (`speech_segments`) is:
- Checked for emptiness (line 111: `if not speech_segments:`)
- Reported as a count in the progress message (line 109)
- **Never passed to ASR**

**Conclusion:** VAD is informational only in v1. It does not influence what audio ASR processes. ASR transcribes the entire audio file regardless of VAD results.

**Fallback behavior:** If VAD detects no speech, `silero_vad_engine.py` lines 167-169 return `[(0.0, duration)]` — the entire audio as one segment. This ensures the pipeline doesn't exit early.

---

### Stage 2: ASR (Automatic Speech Recognition)

**File:** `pipeline/pipeline.py`, line 124

```python
segments = time_stage(STAGE_ASR, self.asr.transcribe, audio, sample_rate, options, cancel)
```

**File:** `pipeline/adapters/whisper_asr_engine.py`, lines 148-227

| Aspect | Value |
|--------|-------|
| Input object | Full audio `np.ndarray` (N,) float32, 16kHz |
| Output object | `list[TranscriptSegment]` — NEW objects |
| Modified object | None (creates new TranscriptSegment instances) |
| Copy or in-place | New list of new objects |
| Information added | `text`, `start`, `end`, `language` |
| Information lost | **Confidence/logprob scores** (transformers returns them but code doesn't capture them) |

**TranscriptSegment creation** (lines 212-217):
```python
segments.append(TranscriptSegment(
    text=text,
    start=float(start),
    end=float(end),
    language=result.get("language"),
))
```

Fields NOT set at creation: `speaker` (defaults to `None`), `words` (defaults to `[]`).

**Chunking is performed by transformers internally** (see Part 2 for details).

**DATA INTEGRITY ISSUE — `end` timestamp can default to 0.0:**

Line 209:
```python
end = ts[1] if ts[1] is not None else 0.0
```

When transformers returns `None` for the end timestamp (which happens for the last chunk), the code sets `end = 0.0` instead of the actual audio duration. This means the **last segment's end time can be 0.0**, which is incorrect.

---

### Stage 3: Alignment (IN-PLACE modification)

**File:** `pipeline/pipeline.py`, line 140

```python
time_stage(STAGE_ALIGNMENT, self.alignment.align, segments, audio, sample_rate, cancel)
```

Note: the return value of `time_stage()` is **not captured** — the method is called for its side effect (in-place modification).

**File:** `pipeline/adapters/wav2vec2_alignment_engine.py`, lines 143-228

| Aspect | Value |
|--------|-------|
| Input object | `list[TranscriptSegment]` + full audio `np.ndarray` |
| Output object | None (returns `None`) |
| Modified object | The SAME `TranscriptSegment` objects in the list (IN-PLACE) |
| Copy or in-place | **IN-PLACE** |
| Information added | `start` (overwritten), `end` (overwritten), `words` (populated) |
| Information lost | **Original ASR timestamps are overwritten** — if alignment produces worse timestamps, the original ASR timestamps are gone |

**Alignment algorithm (lines 186-221):**

1. wav2vec2 runs on the FULL audio (line 174), producing its own independent transcription
2. This wav2vec2 transcription is decoded to a string (line 186)
3. For each Whisper segment, a **string search** (`transcription.find(seg_text)`) finds where the segment text appears in the wav2vec2 transcription (line 199)
4. If found, timestamps are estimated by **character position ratio**: `char_rate = len(transcription) / audio_duration` (line 203)
5. If NOT found (`pos == -1`), the `if pos >= 0:` block is skipped — **timestamps are NOT updated** but `words` IS still populated using the old (potentially wrong) timestamps (lines 211-221)
6. Word timestamps are **evenly distributed** within the segment: `word_duration = (seg.end - seg.start) / len(words)` (line 214)

**CRITICAL FINDING:** This is NOT real CTC forced alignment. The docstring (lines 16-17) explicitly admits: "Uses character-position-based heuristic alignment (not full CTC forced alignment)" and "Word timestamps are evenly distributed within each segment (not acoustically aligned)".

---

### Stage 4: Speaker Diarization (IN-PLACE modification)

**File:** `pipeline/pipeline.py`, line 146

```python
time_stage(STAGE_SPEAKER, self.speaker.diarize, segments, audio, sample_rate, cancel)
```

**File:** `pipeline/adapters/pyannote_speaker_engine.py`, lines 218-409

| Aspect | Value |
|--------|-------|
| Input object | `list[TranscriptSegment]` + full audio `np.ndarray` |
| Output object | None (returns `None`) |
| Modified object | The SAME `TranscriptSegment` objects (IN-PLACE) |
| Copy or in-place | **IN-PLACE** |
| Information added | `speaker` field (e.g., "Speaker 1", "Speaker 2") |
| Information lost | None (only adds, doesn't overwrite existing) |

**Pyannote sees the COMPLETE recording** (line 274-277):
```python
diarization = self._pipeline(
    {"waveform": waveform_tensor, "sample_rate": sample_rate},
    **diarization_params,
)
```

The `waveform_tensor` is the full audio. Pyannote performs speaker embedding clustering across the entire recording.

**Speaker assignment strategy** (lines 372-402):
- For each segment, find the speaker turn with **maximum temporal overlap** with the segment's [start, end] range
- Fallback: midpoint matching (which speaker turn contains the segment's midpoint)
- Last resort: first speaker turn's speaker

**CRITICAL FINDING:** Speaker assignment depends ENTIRELY on segment timestamps being correct. If alignment produced wrong timestamps (which it can, per Stage 3), the speaker assignment will also be wrong.

---

### Stage 5: Transcript Builder (inline, not a separate class)

**File:** `pipeline/pipeline.py`, lines 152-164

```python
full_text = " ".join(s.text for s in segments if s.text).strip()
transcript = Transcript(
    segments=segments,
    full_text=full_text,
    language=options.language if options.language != "auto" else None,
    duration_seconds=len(audio) / sample_rate,
    processing_seconds=round(time.time() - start_time, 2),
    engine_name=self.asr.info.name,
    source_file=source_file,
    stage_timings=stage_timings,
)
```

| Aspect | Value |
|--------|-------|
| Input object | `list[TranscriptSegment]` (already enriched) |
| Output object | `Transcript` dataclass |
| Modified object | None (creates new Transcript, segments are referenced not copied) |
| Copy or in-place | New Transcript object, but `segments` list is the SAME list object |
| Information added | `full_text`, `duration_seconds`, `processing_seconds`, `stage_timings` |
| Information lost | **Speaker labels are NOT in `full_text`** — only text is joined |

---

### Stage 6: UI Signal (Pipeline Worker → Transcription Page)

**File:** `ui/pages/pipeline_worker.py`, lines 192-217

```python
seg_list = []
for seg in transcript.segments:
    seg_list.append({
        "start": seg.start,
        "end": seg.end,
        "text": seg.text,
        "speaker": seg.speaker,
    })
# ...
self.file_done.emit(filename, transcript.full_text, seg_list, stats)
```

| Aspect | Value |
|--------|-------|
| Input object | `Transcript` with `list[TranscriptSegment]` |
| Output object | Signal payload: `(filename: str, full_text: str, seg_list: list[dict], stats: dict)` |
| Modified object | TranscriptSegment objects are converted to plain dicts |
| Copy or in-place | **COPY** — new dict objects |
| Information added | `stats` dict (mode, RTF, stage_timings, etc.) |
| Information lost | **`words` field DROPPED** (word-level timestamps from alignment) |
| Information lost | **`language` field DROPPED** (per-segment language) |

**CRITICAL DATA LOSS:** The `words` field that alignment populated is NEVER sent to the UI. Only 4 fields survive: `start`, `end`, `text`, `speaker`.

---

### Stage 7: UI Display

**File:** `ui/pages/transcription_page.py`, `_show_result()` method

The `seg_list` (list of dicts) is stored in `results_store` and displayed in a `QTableWidget` with 4 columns: start, end, speaker, text.

---

### Stage 8: Export

**File:** `ui/pages/transcription_page.py`, `_export_current()` method

The export handler reads segments FROM the QTableWidget (not from `results_store`), reconstructs `TranscriptSegment` objects with only 4 fields, and passes them to `MultiFormatExportEngine.export()`.

```python
ts_segments.append(TranscriptSegment(
    text=seg.get("text", ""),
    start=seg.get("start", 0.0),
    end=seg.get("end", 0.0),
    speaker=speaker,
))
```

| Aspect | Value |
|--------|-------|
| Input object | QTableWidget rows (4 columns: start, end, speaker, text) |
| Output object | `list[TranscriptSegment]` (reconstructed, incomplete) |
| Modified object | New TranscriptSegment objects |
| Copy or in-place | New objects |
| Information added | None |
| Information lost | **`words` field is empty `[]`** (not reconstructed from table) |
| Information lost | **`language` field is `None`** (not reconstructed from table) |

**CRITICAL:** Even though `MultiFormatExportEngine._to_json()` (export_engine.py lines 114-130) includes `words` and `language` in the JSON output, they will ALWAYS be empty because the reconstructed TranscriptSegment objects don't have them.

---

## PART 2 — Chunking Investigation

### Is chunking fixed length?

**YES.** Chunking is performed by the transformers ASR pipeline internally, using a fixed `chunk_length_s=30` parameter.

**File:** `pipeline/adapters/whisper_asr_engine.py`, line 166:
```python
"chunk_length_s": 30,
```

The transformers pipeline splits the audio into fixed 30-second chunks.

### Is it VAD based?

**NO.** VAD runs before ASR but its output is NOT used to define ASR chunks. ASR receives the full audio array and the transformers pipeline does its own fixed-length chunking internally.

**Evidence:** `pipeline/pipeline.py` line 108 calls VAD, line 124 calls ASR with the same `audio` variable — VAD's `speech_segments` return value is never passed to ASR.

### Is there overlap?

**UNKNOWN from our code.** The overlap behavior is determined by the transformers library's `chunk_length_s` implementation, not by our code. The transformers documentation indicates that `chunk_length_s` uses a sliding window with `stride = chunk_length_s // 2` (50% overlap) by default when `return_timestamps=True`, but this is transformers' internal behavior and cannot be proven from our source code alone.

### Can a sentence be split in half?

**YES.** Since chunking is fixed-length (30s) and not VAD-based or sentence-based, a sentence that spans a 30-second boundary will be split across two chunks.

The `condition_on_prev_tokens=True` parameter (line 186) passes the previous chunk's tokens as context, which helps with continuity, but the resulting TranscriptSegment will still be split at the chunk boundary.

### Can a speaker change happen inside a chunk boundary?

**YES.** A 30-second chunk can contain multiple speakers. The ASR output for that chunk will be a single TranscriptSegment containing text from both speakers. The speaker diarization stage then assigns a SINGLE speaker label to the entire segment (the one with maximum overlap), so the speaker change within the segment is LOST.

### Can a chunk end in the middle of a word or sentence?

**YES.** Fixed-length chunking has no awareness of word or sentence boundaries. A chunk can end mid-word.

### Does the implementation compensate for this?

**PARTIALLY.** The `condition_on_prev_tokens=True` parameter (line 186) passes context from the previous chunk to the next, which helps the model produce more coherent text at boundaries. However:
- There is no word-boundary detection
- There is no sentence-boundary detection
- There is no chunk merging after ASR
- Each chunk produces a separate TranscriptSegment

---

## PART 3 — Speaker Diarization Investigation

### Batch Mode (Transcription Page)

#### Is diarization executed independently for each chunk?

**NO.** In batch mode, Pyannote diarization runs ONCE on the complete recording.

**Evidence:** `pipeline/adapters/pyannote_speaker_engine.py`, lines 274-277:
```python
diarization = self._pipeline(
    {"waveform": waveform_tensor, "sample_rate": sample_rate},
    **diarization_params,
)
```

The `waveform_tensor` is the full audio (line 249: `torch.from_numpy(audio).float()`).

#### Does Pyannote see the complete recording or only the current chunk?

**The complete recording.** See evidence above.

#### Are speaker IDs preserved between chunks?

**N/A in batch mode** — there is only one diarization call for the entire recording. Speaker IDs (SPEAKER_00, SPEAKER_01, etc.) are assigned by Pyannote's clustering algorithm across the full audio and are globally consistent.

#### Can Speaker A become Speaker B in the next chunk?

**NO in batch mode** — speaker IDs are globally consistent because Pyannote clusters speaker embeddings across the entire recording.

**YES in live mode** — see below.

#### Is there any global speaker reconciliation?

**YES in batch mode** — Pyannote's internal clustering provides global reconciliation. The entire recording's speaker embeddings are clustered together, producing consistent speaker IDs.

**NO in live mode** — see below.

### Live Mode (Live Page)

**File:** `ui/pages/live_page.py`, lines 229-235

```python
# Step 2: Speaker diarization (Pyannote)
if hasattr(self, "_speaker_engine") and self._speaker_engine is not None:
    try:
        self._speaker_engine.diarize(
            segments, chunk, SAMPLE_RATE, cancel
        )
```

#### Is diarization executed independently for each chunk?

**YES.** Each 10-second chunk is diarized INDEPENDENTLY. The `chunk` variable (line 234) is a single 10-second audio chunk, not the full recording.

#### Does Pyannote see the complete recording or only the current chunk?

**Only the current chunk.** Each call to `self._speaker_engine.diarize(segments, chunk, ...)` passes only the current 10-second chunk.

#### Are speaker IDs preserved between chunks?

**NO.** Each chunk's Pyannote call produces its own speaker labels (SPEAKER_00, SPEAKER_01) with independent clustering. There is no mechanism to correlate SPEAKER_00 in chunk 1 with SPEAKER_00 in chunk 2.

#### Can Speaker A become Speaker B in the next chunk?

**YES.** Since each chunk is diarized independently with fresh clustering, the same physical speaker can be assigned different speaker IDs in different chunks. Speaker A in chunk 1 might become Speaker B in chunk 2.

#### Is there any global speaker reconciliation?

**NO.** There is no code that maps speaker IDs across chunks. Each chunk's speaker labels are independent.

#### Is speaker information ever discarded?

**NO.** Once `seg.speaker` is set, it is never cleared or overwritten. However, it can be WRONG due to the issues above.

#### Is speaker information merged incorrectly?

**POTENTIALLY YES in live mode.** Since speaker IDs are not consistent across chunks, the exported transcript may show "Speaker 1" and "Speaker 2" in chunk 1, then "Speaker 1" and "Speaker 2" again in chunk 2 — but these may refer to completely different people.

#### Is `min_speakers` / `max_speakers` used in live mode?

**NO.** The live worker (`LiveTranscribeWorker`) does not pass `min_speakers` or `max_speakers` to the Pyannote engine. The `self._speaker_engine` is loaded from `EnginePool` with default settings (no speaker bounds). Only the batch mode (Transcription page) has the UI spin boxes for speaker bounds.

---

## PART 4 — TranscriptSegment Lifecycle: Single Segment Trace

### Creation (ASR Stage)

**File:** `pipeline/adapters/whisper_asr_engine.py`, lines 212-217

```python
TranscriptSegment(
    text=text,           # SET: transcribed text
    start=float(start),  # SET: chunk start timestamp (from transformers)
    end=float(end),      # SET: chunk end timestamp (from transformers, may be 0.0)
    language=result.get("language"),  # SET: detected language for whole audio
    # speaker=None       # NOT SET (defaults to None)
    # words=[]           # NOT SET (defaults to empty list)
)
```

| Field | Value after ASR |
|-------|-----------------|
| `text` | ✅ Set (transcribed text, stripped) |
| `start` | ✅ Set (chunk start time in seconds) |
| `end` | ✅ Set (chunk end time, **may be 0.0** if transformers returns None) |
| `speaker` | ❌ `None` (default) |
| `words` | ❌ `[]` (default) |
| `language` | ✅ Set (language code string, or None if auto-detect) |

### Modification 1: Alignment Stage (IN-PLACE)

**File:** `pipeline/adapters/wav2vec2_alignment_engine.py`, lines 190-221

```python
# Line 208-209: timestamps overwritten (if text found in wav2vec2 transcription)
seg.start = max(0.0, seg_start)
seg.end = min(len(audio) / sample_rate, seg_end)

# Lines 215-221: words list populated
seg.words = []
for i, word in enumerate(words):
    seg.words.append({
        "text": word,
        "start": seg.start + i * word_duration,
        "end": seg.start + (i + 1) * word_duration,
    })
```

| Field | Value after Alignment |
|-------|----------------------|
| `text` | Unchanged |
| `start` | ✅ **OVERWRITTEN** (heuristic estimate from character position) — **only if text was found in wav2vec2 transcription** |
| `end` | ✅ **OVERWRITTEN** (heuristic estimate) — **only if text was found** |
| `speaker` | Unchanged (`None`) |
| `words` | ✅ **POPULATED** (evenly distributed word timestamps) |
| `language` | Unchanged |

**IMPORTANT:** If `transcription.find(seg_text)` returns -1 (text not found), `start` and `end` are NOT overwritten, but `words` IS still populated using the OLD (ASR) timestamps.

### Modification 2: Speaker Diarization Stage (IN-PLACE)

**File:** `pipeline/adapters/pyannote_speaker_engine.py`, lines 400-402

```python
speaker_num = best_speaker.replace("SPEAKER_", "")
seg.speaker = f"Speaker {int(speaker_num) + 1}"
```

| Field | Value after Speaker |
|-------|---------------------|
| `text` | Unchanged |
| `start` | Unchanged |
| `end` | Unchanged |
| `speaker` | ✅ **SET** (e.g., "Speaker 1", "Speaker 2") |
| `words` | Unchanged |
| `language` | Unchanged |

### Conversion to Dict (Pipeline Worker)

**File:** `ui/pages/pipeline_worker.py`, lines 194-199

```python
{
    "start": seg.start,
    "end": seg.end,
    "text": seg.text,
    "speaker": seg.speaker,
}
```

| Field | Survives? |
|-------|-----------|
| `text` | ✅ |
| `start` | ✅ |
| `end` | ✅ |
| `speaker` | ✅ |
| `words` | ❌ **LOST** |
| `language` | ❌ **LOST** |

### Reconstruction for Export

**File:** `ui/pages/transcription_page.py`, `_export_current()`

```python
TranscriptSegment(
    text=seg.get("text", ""),
    start=seg.get("start", 0.0),
    end=seg.get("end", 0.0),
    speaker=speaker,
)
```

| Field | Reconstructed? |
|-------|----------------|
| `text` | ✅ |
| `start` | ✅ |
| `end` | ✅ |
| `speaker` | ✅ |
| `words` | ❌ **`[]` (empty)** |
| `language` | ❌ **`None`** |

---

## PART 5 — Data Integrity: Information Loss Per Stage

| Stage | Could information be lost? | What? | Why? | Conditions |
|-------|---------------------------|-------|------|------------|
| **Audio Loading** | YES | Original sample rate, stereo channels, amplitude | librosa resamples to 16kHz mono and peak-normalizes | Always |
| **VAD** | NO | — | VAD output is informational only, not used to slice audio | — |
| **ASR** | YES | Confidence/logprob scores | transformers returns them but code only extracts text, timestamp, language | Always |
| **ASR** | YES | Correct `end` timestamp for last segment | transformers returns `None` for last chunk's end, code defaults to `0.0` | When audio duration is not a multiple of 30s |
| **ASR** | YES | Silence within chunks | Empty text segments are dropped (`if text:`) | When a chunk contains silence |
| **Alignment** | YES | Original ASR timestamps | Overwritten by heuristic estimates | When `transcription.find(seg_text)` succeeds (pos >= 0) |
| **Alignment** | YES | Accurate word timestamps | Words are evenly distributed, not acoustically aligned | Always |
| **Alignment** | NO | Timestamps (when text not found) | Not overwritten if `pos == -1` | When wav2vec2 transcription doesn't contain Whisper's text |
| **Speaker** | YES | Speaker change within a segment | Only one speaker assigned per segment (maximum overlap) | When a segment spans a speaker boundary |
| **Speaker** | NO | Speaker label | Once set, never cleared | — |
| **Transcript Builder** | YES | Speaker labels in `full_text` | `full_text` only joins `text`, not speaker | Always |
| **UI Signal (Worker→UI)** | YES | `words` field | Dropped during dict conversion | Always |
| **UI Signal (Worker→UI)** | YES | `language` field | Dropped during dict conversion | Always |
| **UI Display** | NO | — | Table stores 4 fields with millisecond precision | — |
| **Export** | YES | `words` field | Not reconstructed from table | Always |
| **Export** | YES | `language` field | Not reconstructed from table | Always |

---

## PART 6 — Validation Gaps

### No Logging
- **Alignment:** No logging of how many segments were successfully aligned vs. how many failed (`pos == -1`). The code silently skips segments where text is not found.
- **Alignment:** No logging of the wav2vec2 transcription (the reference string used for matching). If alignment is wrong, there's no way to inspect what wav2vec2 transcribed.
- **Speaker:** No logging of which speaker turn was assigned to which segment (only total track count and unique speakers are logged).

### No Assertions
- No assertion that `seg.start <= seg.end` after alignment.
- No assertion that `seg.start >= 0`.
- No assertion that segment timestamps are within audio duration bounds.
- No assertion that speaker labels are non-empty after diarization.
- No assertion that `full_text` is non-empty when segments exist.

### No Validation
- No validation that alignment timestamps are "better" than ASR timestamps before overwriting.
- No validation that the wav2vec2 transcription is accurate enough to use as alignment reference.
- No validation that Pyannote speaker turns cover the full audio duration.
- No validation that segment count is consistent before and after alignment/speaker stages.
- No validation that `end` timestamp is not 0.0 (the known bug).

### No Diagnostics
- No diagnostic to show what percentage of segments were successfully aligned.
- No diagnostic to show speaker turn distribution (how many seconds each speaker spoke).
- No diagnostic to show overlap between ASR segments and Pyannote speaker turns.
- No diagnostic to show the difference between ASR timestamps and alignment timestamps.

### No Consistency Checks
- No check that the sum of segment durations is approximately equal to audio duration.
- No check that segments don't overlap (after alignment, timestamps could create overlaps).
- No check that speaker labels are consistent (e.g., Speaker 1 appears in contiguous segments).
- No check that `words` field timestamps are within the segment's [start, end] range.

---

## PART 7 — Root Cause Candidates

### 1. Missing Words

| Hypothesis | Evidence For | Evidence Against | Confidence |
|------------|-------------|-------------------|------------|
| **ASR drops empty-text segments** | `whisper_asr_engine.py` line 211: `if text:` — segments with empty text are silently dropped | If the audio has speech, Whisper should produce text for every chunk | **Medium** |
| **`no_speech_threshold=0.6` filters out low-confidence speech** | `whisper_asr_engine.py` line 196: segments with >60% probability of being non-speech are skipped | This is Whisper's standard behavior and usually correct | **Low** |
| **`max_new_tokens=300` truncates long segments** | `whisper_asr_engine.py` line 179: if a chunk has more than 300 tokens of speech, the text is cut off | 300 tokens is ~150 words, which is a lot for 30 seconds | **Low** |
| **`condition_on_prev_tokens=True` causes token budget exhaustion** | The decoder_input_ids length (107 in the user's error) + max_new_tokens (300) = 407, close to the 448 limit. If the previous chunk was very long, less budget remains for new tokens. | The error was fixed by reducing to 300, but truncation could still happen silently | **Medium** |

### 2. Broken Sentences

| Hypothesis | Evidence For | Evidence Against | Confidence |
|------------|-------------|-------------------|------------|
| **Fixed 30s chunking splits sentences at boundaries** | `whisper_asr_engine.py` line 166: `chunk_length_s=30` — fixed-length, not sentence-aware. A sentence spanning the 30s boundary will be split into two segments. | `condition_on_prev_tokens=True` provides context, but produces separate segments | **HIGH** |
| **Each chunk produces a separate TranscriptSegment** | `whisper_asr_engine.py` lines 206-217: each chunk in `result["chunks"]` becomes a separate TranscriptSegment. No merging of adjacent segments. | — | **HIGH** |
| **Alignment may produce incorrect timestamps that make segments appear non-contiguous** | `wav2vec2_alignment_engine.py` lines 199-205: heuristic character-position alignment can produce timestamps that don't align with actual speech boundaries | This would affect timestamp accuracy, not necessarily sentence splitting | **Medium** |

### 3. Only Two Speakers Detected Instead of Three

| Hypothesis | Evidence For | Evidence Against | Confidence |
|------------|-------------|-------------------|------------|
| **Pyannote auto-detection fails to distinguish similar voices** | Pyannote uses acoustic embedding clustering. If two speakers have similar voice characteristics (same gender, similar pitch), the clustering may merge them. This is a known Pyannote limitation. | The user can set `min_speakers=3` in the UI, but this only exists in batch mode, not live mode. | **HIGH** |
| **Live mode: each chunk is diarized independently** | `live_page.py` line 234: `self._speaker_engine.diarize(segments, chunk, ...)` — only 10 seconds of audio per call. Pyannote has very little data to distinguish speakers in 10 seconds. | Batch mode sees the full audio, so this only applies to live mode. | **HIGH** (for live mode) |
| **Live mode: no `min_speakers` / `max_speakers` parameter** | `live_page.py` does not pass speaker bounds to the Pyannote engine. Only batch mode has the UI spin boxes. | Batch mode has the spin boxes, so this only affects live mode. | **HIGH** (for live mode) |
| **Speaker assignment depends on segment timestamps** | `pyannote_speaker_engine.py` lines 380-388: speaker is assigned by maximum temporal overlap with segment [start, end]. If alignment produced wrong timestamps, the overlap calculation is wrong, and the wrong speaker may be assigned. | This would cause incorrect assignment, not necessarily fewer speakers detected. | **Medium** |

### 4. Incorrect Speaker Assignment

| Hypothesis | Evidence For | Evidence Against | Confidence |
|------------|-------------|-------------------|------------|
| **Alignment produced wrong timestamps, causing wrong overlap calculation** | `wav2vec2_alignment_engine.py` lines 199-205: alignment uses heuristic character-position matching. If wav2vec2's transcription differs from Whisper's (common), `pos == -1` and timestamps are NOT updated. If `pos >= 0` but the character rate is wrong, timestamps are overwritten with wrong values. | If alignment fails (pos == -1), original ASR timestamps are kept, which are chunk boundaries (less precise but not necessarily wrong). | **HIGH** |
| **Segment spans a speaker boundary** | `pyannote_speaker_engine.py` lines 380-388: only ONE speaker is assigned per segment (maximum overlap). If a 30-second segment contains 2 speakers, only the majority speaker is assigned. | This is a known limitation of segment-level diarization. | **HIGH** |
| **Last resort fallback assigns first speaker** | `pyannote_speaker_engine.py` lines 397-398: if no overlap and no midpoint match, the first speaker turn's speaker is assigned. This is arbitrary. | This only triggers when segments are completely outside all speaker turns, which should be rare. | **Low** |
| **`end` timestamp is 0.0 for the last segment** | `whisper_asr_engine.py` line 209: `end = ts[1] if ts[1] is not None else 0.0`. A segment with `end=0.0` has zero duration, so overlap calculation will always be 0, and the midpoint will be 0.0 — likely matching the first speaker turn. | This only affects the last segment. | **Medium** |

### 5. Missing Transcript Segments

| Hypothesis | Evidence For | Evidence Against | Confidence |
|------------|-------------|-------------------|------------|
| **ASR drops segments with empty text** | `whisper_asr_engine.py` line 211: `if text:` — empty-text segments are silently dropped. If Whisper produces an empty string for a chunk (e.g., silence, hallucination filter), that segment is lost. | This is intentional (filtering silence), but could drop valid speech if Whisper fails. | **Medium** |
| **`max_new_tokens=300` truncation** | If a chunk has very dense speech, 300 tokens may not be enough, and the text is cut off mid-sentence. The truncated portion is lost. | 300 tokens ≈ 150 words, which is a lot for 30 seconds. | **Low** |
| **Alignment exception silently caught** | `wav2vec2_alignment_engine.py` lines 223-228: if alignment raises an exception, it's caught and re-raised as `EngineRuntimeError`. If the pipeline catches this, the entire pipeline fails (not just one segment). | The pipeline doesn't catch per-segment errors in alignment. | **Low** |
| **No segments lost in pipeline stages** | The pipeline passes the SAME `segments` list through all stages. No stage removes segments from the list. Alignment and Speaker only modify IN-PLACE. | — | **Confirmed: NO segment loss in pipeline stages** |

---

## Summary of Confirmed Issues

1. **VAD output is NOT used by ASR** — VAD is informational only. ASR transcribes the full audio.
2. **Alignment is heuristic, not real CTC** — character-position matching with even word distribution.
3. **`words` and `language` fields are LOST** at the Worker→UI conversion (dict with only 4 fields).
4. **`end` timestamp can be 0.0** for the last segment (transformers returns None, code defaults to 0.0).
5. **Live mode diarization is per-chunk** — no global speaker reconciliation, speaker IDs not consistent across chunks.
6. **Live mode has no `min_speakers` / `max_speakers`** — only batch mode has the UI control.
7. **Segment-level speaker assignment** — one speaker per segment, speaker changes within a segment are lost.
8. **No validation, assertions, or consistency checks** anywhere in the pipeline.
9. **Alignment silently fails** when wav2vec2 transcription doesn't contain Whisper's text (`pos == -1`), but still populates `words` using old timestamps.
