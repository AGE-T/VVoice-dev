# VibeVoice Studio — Implementation Roadmap (FROZEN)

> **Status:** FROZEN. Implementation can begin.
>
> **Principle:** Simpler is better. Every change must improve quality, UX, maintainability, or enable a future feature. No complexity without justification.
>
> **Rules:**
> 1. Diagnostic information (warnings, consistency checks) stays in logs. Do not store inside the Conversation model unless there is a clear user-facing need.
> 2. Segment splitting uses the simplest heuristic first. No sophisticated text splitting unless testing proves it's necessary.
> 3. The application must remain fully functional after every milestone.

---

## Phase 0: Technology Validation

**Goal:** Validate faster-whisper on Windows before any implementation work. If it doesn't work, the entire V2 plan changes.

**Estimated effort:** 3 hours

---

### Task 0.1: Install faster-whisper + CTranslate2 on Windows

**Purpose:** Verify faster-whisper can be installed and loaded on the target Windows environment.

**Files:**
- `requirements.txt` (add faster-whisper for testing)
- `setup_python.py` (add to verification list)

**Steps:**
1. Add `faster-whisper>=1.0.0` to requirements.txt
2. Install: `pip install faster-whisper`
3. Verify CTranslate2 GPU support: `python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count())"`
4. If CTranslate2 doesn't detect CUDA, install cuBLAS + cuDNN DLLs (document the exact steps)
5. Add `faster-whisper` to setup_python.py package verification list

**Effort:** 1 hour

**Dependencies:** None

**Validation:**
- `from faster_whisper import WhisperModel` succeeds
- `ctranslate2.get_cuda_device_count()` returns >= 1
- Model loads with `compute_type="int8"` on GPU

**Rollback risk:** None — testing only, no production code changes.

**Gate:** If CTranslate2 cannot run on GPU on Windows, STOP. Re-evaluate whether to keep transformers Whisper for V2.

---

### Task 0.2: Create FasterWhisperAsrEngine adapter (prototype)

**Purpose:** Prototype adapter that uses faster-whisper. Test transcription + word timestamps.

**Files:**
- `pipeline/adapters/faster_whisper_asr_engine.py` (NEW)

**Steps:**
1. Implement `AsrEngine` interface (initialize, load, unload, is_ready, transcribe)
2. Use `WhisperModel("openai/whisper-large-v3-turbo", device="cuda", compute_type="int8")`
3. In `transcribe()`:
   ```python
   segments_gen, info = model.transcribe(
       audio, language=lang_name, word_timestamps=True,
       vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500),
   )
   ```
4. Convert faster-whisper segments to `TranscriptSegment`:
   - `seg.text` -> `text`
   - `seg.start`, `seg.end` -> `start`, `end`
   - `seg.words` -> `words` list of dicts: `{"text": w.word, "start": w.start, "end": w.end}`
   - `seg.avg_logprob` -> `confidence` (convert: `np.exp(avg_logprob)`)
5. `info.language` -> `language` field on each segment

**Effort:** 2 hours

**Dependencies:** Task 0.1

**Validation:**
- Load model on GPU
- Transcribe a short Hungarian audio file (30 seconds)
- Segments have `text`, `start`, `end`, `words` populated
- `words` list has `text`, `start`, `end` for each word
- Transcription text matches Whisper output (same model)

**Rollback risk:** None — new file, doesn't affect existing code.

**Gate:** If transcription fails or word timestamps are empty, investigate before proceeding.

---

### Task 0.3: Benchmark faster-whisper vs transformers on Hungarian

**Purpose:** Gate 1 — validate word timestamp quality on Hungarian. Decide whether to remove alignment.

**Files:**
- `docs/BENCHMARK_RESULTS.md` (NEW — document results)

**Steps:**
1. Prepare 2-3 Hungarian audio files (different speakers, 2-5 minutes each)
2. Run BOTH engines on the same files:
   - **Engine A:** transformers Whisper + wav2vec2 alignment (current V1 pipeline)
   - **Engine B:** faster-whisper with native word timestamps (prototype from Task 0.2)
3. Compare:
   - Transcription text (should be identical — same model weights)
   - Word timestamp accuracy: export SRT from both, visually inspect word boundaries
   - Speed: time the full transcription (Engine A vs Engine B)
   - VRAM: `nvidia-smi` during run
4. Document results in `docs/BENCHMARK_RESULTS.md`:
   - Table: file, engine, speed, VRAM, word timestamp quality (1-5 visual score)
   - Decision: "Remove alignment" or "Keep alignment"
5. Decision criteria:
   - If Engine B word timestamps >= 80% as good as Engine A -> remove alignment (Task 3.3)
   - If Engine B word timestamps < 80% -> keep wav2vec2 alignment, still migrate for speed

**Effort:** Included in Task 0.2 time (run benchmarks during prototype testing)

**Dependencies:** Task 0.2

**Validation:** Benchmark document exists. Decision is documented with evidence.

**Rollback risk:** None — benchmark only.

**Gate:** This decision determines whether Task 3.3 (remove alignment) is executed.

---

### Phase 0 Regression Checklist

After Phase 0, verify the application is still fully functional:
- [ ] V1 pipeline still works (no changes to production code)
- [ ] App launches without errors
- [ ] Transcription (transformers Whisper) still works
- [ ] Live mode still works
- [ ] Export still works
- [ ] faster-whisper prototype loads and transcribes (separate from production)

---

## Milestone 1: Data Model + Essential Remediation

**Goal:** Fix proven bugs, establish the `Conversation` root object, preserve data through the pipeline.

**Estimated effort:** 4 hours

---

### Task 1.1: Add `Conversation` and `ConversationMetadata` to types.py

**Purpose:** Establish the root object. Separate content from metadata.

**Files:**
- `pipeline/types.py`

**Steps:**
1. Add `ConversationMetadata` dataclass:
   ```python
   @dataclass
   class ConversationMetadata:
       source_file: str = ""
       duration_seconds: float = 0.0
       processing_seconds: float = 0.0
       created_at: str = field(default_factory=lambda: datetime.now().isoformat())
       engine_name: str = ""
       language: Optional[str] = None
       stage_timings: dict = field(default_factory=dict)
       schema_version: str = "1.0"
   ```
2. Add `Conversation` dataclass:
   ```python
   @dataclass
   class Conversation:
       segments: list[TranscriptSegment] = field(default_factory=list)
       full_text: str = ""
       metadata: ConversationMetadata = field(default_factory=ConversationMetadata)
   ```
3. Add derived properties on `Conversation` (all computed on-demand, no caching):
   - `speakers` -> list of unique speaker strings, ordered by first appearance
   - `has_speakers` -> bool, True if any segment has a speaker
   - `full_text_with_speakers` -> str, "[Speaker N] text" per segment
   - `char_count` -> int
   - `word_count` -> int
   - `segment_count` -> int
4. Add `confidence: Optional[float] = None` field to `TranscriptSegment`
5. Keep `Transcript` as a deprecated alias: `Transcript = Conversation`

**Effort:** 30 min

**Dependencies:** None

**Validation:** `python3 -m py_compile pipeline/types.py` passes. `Conversation` has all properties.

**Rollback risk:** None — additive only, `Transcript` alias prevents breakage.

**Note:** No `consistency_issues` or diagnostic fields in `ConversationMetadata`. Diagnostics go to logs only.

---

### Task 1.2: Fix `end=0.0` timestamp bug

**Purpose:** Last segment gets correct end timestamp (was defaulting to 0.0).

**Files:**
- `pipeline/adapters/whisper_asr_engine.py` (line ~209)

**Steps:**
1. Compute `audio_duration = len(audio) / sample_rate` before the segment loop
2. Change `end = ts[1] if ts[1] is not None else 0.0` to `end = ts[1] if ts[1] is not None else audio_duration`

**Effort:** 5 min

**Dependencies:** None

**Validation:** Transcribe a file where duration is not a multiple of 30s. Last segment `end` != 0.0.

**Rollback risk:** None — 0.0 was always wrong.

---

### Task 1.3: Preserve `words` and `language` in Worker->UI dict

**Purpose:** Stop losing word-level timestamps and language at the signal boundary.

**Files:**
- `ui/pages/pipeline_worker.py` (lines 194-199)

**Steps:**
1. Add `"words": seg.words` and `"language": seg.language` to the `seg_list.append({...})` dict

**Effort:** 5 min

**Dependencies:** None

**Validation:** Transcribe a file. Check `seg_list` dicts contain `words` and `language` keys.

**Rollback risk:** None — adding fields to a dict is backward-compatible.

---

### Task 1.4: Reconstruct `words`/`language` for export

**Purpose:** Export uses the full segment data, not just the 4-column QTableWidget.

**Files:**
- `ui/pages/transcription_page.py` (`_export_current` method)

**Steps:**
1. Read segments from `self._results_store[item_id]` (which has the full dict with words/language) instead of from QTableWidget
2. Reconstruct `TranscriptSegment` with `words=seg.get("words", [])` and `language=seg.get("language")`
3. Keep QTableWidget as display only

**Effort:** 30 min

**Dependencies:** Task 1.3

**Validation:** Export JSON. Verify `words` array is populated (not empty). Verify `language` field is set.

**Rollback risk:** Low — if `results_store` doesn't have the data (old results), falls back to empty `words` and `None` language.

---

### Task 1.5: Disable live-mode diarization

**Purpose:** Per-chunk diarization produces inconsistent speaker IDs. Live mode is ASR-only.

**Files:**
- `ui/pages/live_page.py` (`LiveTranscribeWorker.run()`, lines 229-238)

**Steps:**
1. Comment out the `self._speaker_engine.diarize(...)` call
2. Add a comment: "Live mode is ASR-only. Use batch mode (Whisper + Diarization) for speaker labels."
3. All live segments get `speaker = None` (displayed as "Speaker 1" by default)

**Effort:** 10 min

**Dependencies:** None

**Validation:** Start live recording. No speaker labels appear. No "Diarization Not Active" warning.

**Rollback risk:** Low — live speaker labels were wrong anyway.

---

### Task 1.6: Pipeline produces `Conversation` instead of `Transcript`

**Purpose:** The pipeline returns the new root object.

**Files:**
- `pipeline/pipeline.py` (lines 149-167)

**Steps:**
1. Replace `Transcript(...)` with `Conversation(...)` + `ConversationMetadata(...)`
2. Move `language`, `duration_seconds`, `processing_seconds`, `created_at`, `engine_name`, `source_file`, `stage_timings` into `ConversationMetadata`
3. Keep `segments` and `full_text` on `Conversation`
4. Since `Transcript` is an alias, the return type annotation can stay `Transcript` for now

**Effort:** 20 min

**Dependencies:** Task 1.1

**Validation:** Transcribe a file. `pipeline.process_file()` returns a `Conversation` instance. `conversation.speakers` returns the speaker list.

**Rollback risk:** None — `Transcript` alias ensures backward compat.

---

### Task 1.7: Add timestamp validation (to logs, not to model)

**Purpose:** Catch timestamp corruption early. Diagnostics go to logs only.

**Files:**
- `pipeline/adapters/whisper_asr_engine.py` (after segment creation)
- `pipeline/adapters/wav2vec2_alignment_engine.py` (after timestamp update)
- `pipeline/pipeline.py` (after each stage)

**Steps:**
1. After ASR: `logger.warning` if `seg.start < 0` or `seg.end < seg.start` or `seg.end > audio_duration + 0.1`
2. After alignment: same checks
3. After speaker: `logger.warning` if `seg.speaker is None`
4. Do NOT store these warnings in the Conversation model — logs only

**Effort:** 30 min

**Dependencies:** None

**Validation:** Transcribe a file. Check logs for any warnings. No crashes on normal audio.

**Rollback risk:** None — logging only, no behavior change.

---

### Task 1.8: Add speaker diarization diagnostics (to logs)

**Purpose:** Log speaker turn distribution for debugging.

**Files:**
- `pipeline/adapters/pyannote_speaker_engine.py`

**Steps:**
1. After extracting `speaker_turns`, log per-speaker: turn count, total duration
2. After assigning speakers to segments, log: assigned count, unassigned count
3. Convert existing `print()` statements to `logger.info()`

**Effort:** 15 min

**Dependencies:** None

**Validation:** Transcribe a multi-speaker file. Check logs for speaker distribution.

**Rollback risk:** None — logging only.

---

### Task 1.9: Add consistency checks (to logs)

**Purpose:** Validate the final Conversation before returning. Diagnostics go to logs only.

**Files:**
- `pipeline/pipeline.py` (before `return conversation`)

**Steps:**
1. Check: segment durations sum approx= audio duration (+/-10%) — log warning if not
2. Check: no segment has `end < start` — log warning
3. Check: no segment has `end = 0.0` — log warning
4. Check: every segment has a speaker (if diarization ran) — log warning
5. Log all issues as `logger.warning()`
6. Do NOT add `consistency_issues` to `ConversationMetadata` — logs only

**Effort:** 20 min

**Dependencies:** Task 1.6

**Validation:** Transcribe a file. Check logs for consistency warnings.

**Rollback risk:** None — diagnostic only.

---

### Task 1.10: Add zero-duration fallback

**Purpose:** Prevent zero-duration segments from reaching speaker diarization.

**Files:**
- `pipeline/adapters/wav2vec2_alignment_engine.py` (after timestamp update loop)

**Steps:**
1. After alignment, loop through segments
2. If `seg.end <= seg.start`: set `seg.end = min(seg.start + 1.0, audio_duration)`
3. Log a warning

**Effort:** 10 min

**Dependencies:** None

**Validation:** Transcribe a file with silence. No zero-duration segments in export.

**Rollback risk:** Low — only affects broken segments.

---

### Task 1.11: Fix alignment silent failure

**Purpose:** Don't populate `words` with wrong timestamps when alignment fails.

**Files:**
- `pipeline/adapters/wav2vec2_alignment_engine.py` (lines 190-221)

**Steps:**
1. Add `aligned_count = 0` and `failed_count = 0` counters
2. When `pos == -1`: increment `failed_count`, `continue` (skip word population)
3. When `pos >= 0`: increment `aligned_count`, populate words
4. After loop: `logger.info("Alignment: %d/%d segments aligned", aligned_count, aligned_count + failed_count)`

**Effort:** 20 min

**Dependencies:** None

**Validation:** Transcribe a file. Check logs for alignment success rate. Check that failed segments have empty `words`.

**Rollback risk:** Low — segments that previously had wrong word timestamps will now have empty `words`. This is correct.

---

### Milestone 1 Regression Checklist

After M1, verify the application is fully functional:
- [ ] App launches without errors
- [ ] Transcription (Whisper + Diarization mode) works end-to-end
- [ ] Transcription (Whisper Only mode) works
- [ ] Transcription (MOSS End-to-End mode) works
- [ ] Live mode works (ASR-only, no diarization)
- [ ] Export TXT works
- [ ] Export SRT works (with timestamps)
- [ ] Export JSON works (with `words` and `language` fields populated)
- [ ] Export DOCX works
- [ ] History page shows past transcriptions
- [ ] Settings page works (HF token, Test Token button)
- [ ] Diagnostics page runs checks
- [ ] No new console errors or warnings (except expected logging)
- [ ] `Conversation` object is returned by pipeline
- [ ] Last segment `end` != 0.0
- [ ] Logs show alignment success rate
- [ ] Logs show speaker distribution

---

## Milestone 2: Segment Splitting

**Goal:** Improve speaker assignment by splitting segments at speaker boundaries.

**Estimated effort:** 1.5 hours

---

### Task 2.1: Add segment splitting to Pyannote (simplest heuristic)

**Purpose:** Split segments at speaker boundaries for better speaker assignment.

**Files:**
- `pipeline/adapters/pyannote_speaker_engine.py` (in `diarize()` method, after speaker assignment)

**Steps:**
1. After getting `speaker_turns` and BEFORE assigning speakers, check each segment for multiple overlapping speakers
2. **Simplest heuristic first:**
   - If a segment overlaps with 2+ different speaker turns
   - AND each overlap is > 1 second
   - -> split the segment at the speaker turn boundary
3. Split implementation:
   - Find the speaker turn boundary within the segment
   - Split text by word count proportional to duration ratio (simple proportional split, no NLP)
   - Create two new TranscriptSegment objects
   - Assign the correct speaker to each
4. Replace segments list in-place: `segments.clear()` + `segments.extend(new_segments)`
5. Log: `"Split N segments into M (speaker boundary splits)"`

**Effort:** 1 hour

**Dependencies:** None (works with current V1 too)

**Validation:** Transcribe a multi-speaker file. Check that segments with speaker changes are split. Check speaker labels are more accurate.

**Rollback risk:** Medium — changes segment count. If splitting is too aggressive, may produce very short segments. Start conservative (only split if each overlap > 1s).

**Note:** This is the simplest possible heuristic. If testing shows it's insufficient, we can add smarter text splitting later. But start simple.

---

### Task 2.2: Add simple fragment merging

**Purpose:** Merge consecutive same-speaker fragments if sentences are split across chunks.

**Files:**
- `pipeline/pipeline.py` (after speaker stage, before building Conversation)

**Steps:**
1. Add `_merge_fragments(segments)` function:
   - If segment N and N+1 have the same speaker
   - AND gap < 1.0 second
   - AND segment N doesn't end with punctuation (`. ! ?`)
   - -> merge: combine text, extend end time, merge words lists
2. Call after speaker diarization, before building `full_text`
3. Log: `"Merged N fragment pairs"`

**Effort:** 30 min

**Dependencies:** None

**Validation:** Transcribe a file with long sentences spanning chunk boundaries. Check that fragments are merged. Check text readability.

**Rollback risk:** Low — if merging is too aggressive, sentences may run together. Tune the gap threshold.

---

### Milestone 2 Regression Checklist

After M2, verify:
- [ ] App launches without errors
- [ ] Transcription works end-to-end (all 3 modes)
- [ ] Multi-speaker files have more accurate speaker labels
- [ ] Segments with speaker changes are split (not one speaker per 30s segment)
- [ ] Sentence fragments are merged (no 5-6 piece sentences)
- [ ] Export works (all formats)
- [ ] Live mode works
- [ ] No new console errors

---

## Milestone 3: faster-whisper Migration

**Goal:** Replace transformers Whisper with faster-whisper in the production pipeline.

**Estimated effort:** 3 hours

**Prerequisite:** Phase 0 validation passed (faster-whisper works on Windows, benchmark completed).

---

### Task 3.1: Add FasterWhisperAsrEngine to EnginePool

**Purpose:** EnginePool can load and cache faster-whisper.

**Files:**
- `pipeline/engine_pool.py`

**Steps:**
1. Import `FasterWhisperAsrEngine` (from Phase 0 prototype)
2. In `get_asr()`: use `FasterWhisperAsrEngine` instead of `WhisperAsrEngine`
3. Keep `WhisperAsrEngine` as a fallback (if faster-whisper fails to load, fall back to transformers)

**Effort:** 30 min

**Dependencies:** Phase 0 (Task 0.2)

**Validation:** EnginePool loads faster-whisper. Transcription works end-to-end.

**Rollback risk:** Low — fallback to transformers Whisper if faster-whisper fails.

---

### Task 3.2: Update PipelineWorker to use faster-whisper

**Purpose:** The worker uses faster-whisper as the ASR engine.

**Files:**
- `ui/pages/pipeline_worker.py`

**Steps:**
1. No code change needed — EnginePool handles engine selection
2. Verify: worker calls `engine_pool.get_asr(mode, status_cb)` which returns faster-whisper

**Effort:** 10 min (testing only)

**Dependencies:** Task 3.1

**Validation:** Full transcription run uses faster-whisper. Check logs for faster-whisper engine status. Verify 4x speedup.

**Rollback risk:** None — EnginePool abstracts the engine choice.

---

### Task 3.3: Remove wav2vec2 alignment (CONDITIONAL — only if Phase 0 Gate passed)

**Purpose:** Eliminate the alignment stage if Gate 1 benchmark showed faster-whisper native timestamps are sufficient.

**Condition:** Only if Task 0.3 benchmark decision was "remove alignment".

**Files:**
- `pipeline/pipeline.py` (remove alignment stage)
- `pipeline/engine_pool.py` (remove alignment loading)
- `ui/pages/pipeline_worker.py` (remove alignment status)

**Steps:**
1. In `pipeline.py`: remove `time_stage(STAGE_ALIGNMENT, ...)` call
2. In `engine_pool.py`: `get_alignment()` always returns `PassthroughAlignmentEngine`
3. In `pipeline_worker.py`: remove alignment status reporting
4. Keep `wav2vec2_alignment_engine.py` file (for fallback if needed later)

**Effort:** 30 min

**Dependencies:** Phase 0 Task 0.3 (benchmark decision = "remove")

**Validation:** Transcribe a file. No alignment stage in logs. Word timestamps come from faster-whisper. Check JSON export — `words` still populated.

**Rollback risk:** Medium — if word timestamps are worse than expected, revert by re-enabling alignment. Keeping the file makes rollback easy.

**If benchmark decision was "keep alignment":** Skip this task. faster-whisper still runs, but alignment still runs after it. The pipeline has 5 stages instead of 4.

---

### Task 3.4: Update requirements.txt and setup_python.py

**Purpose:** Production dependencies include faster-whisper.

**Files:**
- `requirements.txt`
- `setup_python.py`
- `README.md` (document cuBLAS/cuDNN requirement)

**Steps:**
1. Ensure `faster-whisper>=1.0.0` is in requirements.txt (from Phase 0)
2. Ensure `faster-whisper` is in setup_python.py verification list (from Phase 0)
3. Document cuBLAS/cuDNN requirement in README
4. Update run.bat if needed (verify faster-whisper package)

**Effort:** 15 min

**Dependencies:** Task 3.1

**Validation:** Fresh install on a clean venv works. `run.bat` verifies faster-whisper.

**Rollback risk:** None.

---

### Milestone 3 Regression Checklist

After M3, verify:
- [ ] App launches without errors
- [ ] faster-whisper loads on GPU (check logs)
- [ ] Transcription is 4x faster than V1 (time a 10-min file)
- [ ] VRAM usage is lower (check nvidia-smi)
- [ ] Transcription (Whisper + Diarization mode) works end-to-end
- [ ] Transcription (Whisper Only mode) works
- [ ] Word timestamps present in JSON export
- [ ] Speaker labels correct (segment splitting from M2 still works)
- [ ] Fragment merging still works
- [ ] Export works (all formats)
- [ ] Live mode works (ASR-only)
- [ ] History page works
- [ ] Settings page works
- [ ] Diagnostics page works
- [ ] No new console errors
- [ ] If alignment removed: no alignment stage in logs, words still populated
- [ ] If alignment kept: alignment runs after faster-whisper, words from both

---

## Summary

| Phase/Milestone | Tasks | Effort | Outcome |
|----------------|-------|--------|---------|
| **Phase 0: Technology Validation** | 3 | 3h | faster-whisper validated on Windows, benchmark decision |
| **M1: Data Model + Remediation** | 11 | 4h | Conversation object, bug fixes, data preservation |
| **M2: Segment Splitting** | 2 | 1.5h | Better speaker assignment, fragment merging |
| **M3: Production Migration** | 4 | 3h | faster-whisper live, alignment removed (conditional) |
| **Total** | **20** | **11.5h** | **V2 complete** |

---

## Complexity Justification

Per the user's request, here are all places where the roadmap adds complexity beyond the minimum:

### 1. `ConversationMetadata` (separate dataclass, 8 lines)

**Why not just flat fields on `Conversation`?**

A separate class costs 8 lines but provides clean separation: `conversation.segments` (content) vs `conversation.metadata` (processing info). Export can choose to include/exclude metadata.

**Simpler alternative:** Flat fields on `Conversation`. This works but mixes concerns. The 8-line cost is worth the clarity.

### 2. Segment splitting (~30 lines)

**Why not just assign one speaker per segment?**

The user's primary complaint is "speaker diarization doesn't work well." The root cause is that 30-second segments contain multiple speakers, and only one is assigned. Splitting is the direct fix.

**Simpler alternative:** Don't split. But this doesn't solve the user's problem.

**Note:** We use the simplest heuristic first (proportional word split by duration). No NLP, no sentence detection. If testing proves this insufficient, we add smarter splitting later.

### 3. Fragment merging (~15 lines)

**Why not let segments be fragmented?**

The user reported "a sentence appears in 5-6 pieces." Fragment merging is a 15-line function that directly addresses this.

**Simpler alternative:** Don't merge. But the transcript is hard to read.

### Everything else

All other tasks are bug fixes, validation/logging, or engine migration. No architectural complexity.

---

## Roadmap is FROZEN

This roadmap is now the agreed implementation plan. No further design changes. Implementation begins with Phase 0, Task 0.1.
