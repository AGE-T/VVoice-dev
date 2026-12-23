# Milestone 1 — Validation Report

> **Status:** M1 temporarily frozen for validation. No new features until M1 passes.

---

## 1. Pipeline Integrity — Field Survival Check

### Field trace: ASR → Conversation → Worker → results_store → Export

| Field | ASR creates | Pipeline passes | Worker dict | results_store | Export reconstructs | Status |
|-------|------------|----------------|-------------|---------------|-------------------|--------|
| `text` | ✅ | ✅ (in-place) | ✅ `seg.text` | ✅ (in tuple) | ✅ `seg.get("text")` | ✅ SURVIVES |
| `start` | ✅ | ✅ (in-place) | ✅ `seg.start` | ✅ | ✅ `seg.get("start")` | ✅ SURVIVES |
| `end` | ✅ | ✅ (in-place) | ✅ `seg.end` | ✅ | ✅ `seg.get("end")` | ✅ SURVIVES |
| `speaker` | None (set by Pyannote) | ✅ (in-place) | ✅ `seg.speaker` | ✅ | ✅ `seg.get("speaker")` | ✅ SURVIVES |
| `words` | ✅ (from ASR/alignment) | ✅ (in-place) | ✅ `seg.words` | ✅ | ✅ `seg.get("words", [])` | ✅ SURVIVES |
| `language` | ✅ `result.get("language")` | ✅ (in-place) | ✅ `seg.language` | ✅ | ✅ `seg.get("language")` | ✅ SURVIVES |
| `confidence` | None (V1 Whisper) / ✅ (V2 faster-whisper) | ✅ (in-place) | ✅ `seg.confidence` | ✅ | ✅ `seg.get("confidence")` | ✅ SURVIVES |

**Result: ALL 7 fields survive the complete pipeline. No data loss.**

### Early return paths (no speech / no transcription)

Both early return paths in `pipeline.py` now use `Conversation()` + `ConversationMetadata()`:
- `return Conversation(full_text="(no speech detected)", metadata=ConversationMetadata(...))`
- `return Conversation(full_text="(no transcription produced)", metadata=ConversationMetadata(...))`

**No flat `Transcript()` calls remain in the codebase.** Verified with grep.

---

## 2. Conversation Integrity — Single Source of Truth

### Where does the UI read data from?

| UI component | Data source | Correct? |
|-------------|-----------|----------|
| Transcript display (`_transcript_edit`) | `text` parameter (from `file_done` signal) | ✅ |
| Segments table (`_segments_table`) | `segments` list (from `file_done` signal) | ✅ |
| Stats labels | `stats` dict (from `file_done` signal) | ✅ |
| Export (`_export_current`) | `results_store[item_id]` (full dict with words/language/confidence) | ✅ |
| Result selector | `results_store` keys | ✅ |

### Where does Export read data from?

```python
# _export_current() now reads from results_store:
store_data = self._results_store.get(self._current_result_item)
if store_data and len(store_data) >= 3:
    segments = store_data[2]  # (filename, text, segments, stats)
```

**Export no longer reads from QTableWidget.** It reads the full segment dicts from `results_store`, which preserves all 7 fields. The QTableWidget is display-only.

### Conversation as root object

```python
# pipeline.py returns Conversation:
conversation = Conversation(
    segments=segments,
    full_text=full_text,
    metadata=ConversationMetadata(...),
)

# Worker accesses conversation.metadata:
stats = {
    "model_name": transcript.metadata.engine_name,
    "duration_seconds": transcript.metadata.duration_seconds,
    ...
}
```

**Conversation is the single source of truth.** All metadata flows through `conversation.metadata`.

---

## 3. Export Validation — Every Format

| Format | Fields preserved | Verification |
|--------|-----------------|-------------|
| **TXT** | `full_text` only (by design — plain text) | ✅ Correct — TXT has no metadata |
| **JSON** | `start`, `end`, `text`, `speaker`, `words`, `language`, `confidence` | ✅ **FIXED** — added `confidence` field (was missing) |
| **SRT** | `start`, `end`, `speaker`, `text` | ✅ Correct — SRT is subtitle format (no words/confidence by spec) |
| **VTT** | `start`, `end`, `speaker`, `text` | ✅ Correct — VTT is subtitle format (speaker as `<v Speaker>`) |
| **CSV** | `start`, `end`, `speaker`, `text`, `language`, `confidence` | ✅ **FIXED** — added `language` and `confidence` columns (were missing) |
| **Markdown** | `speaker`, `start` (as timestamp), `text` | ✅ Correct — Markdown is human-readable format |
| **DOCX** | `speaker`, `start` (as timestamp), `text` | ✅ Correct — Word document format |

### Fixes applied during validation

1. **JSON export** — was missing `confidence` field. Added: `"confidence": s.confidence`
2. **CSV export** — was missing `language` and `confidence` columns. Added both.
3. **Early return paths** — 2 paths in `pipeline.py` were still using flat `Transcript()` constructor. Fixed to use `Conversation()` + `ConversationMetadata()`.

---

## 4. Regression Test Checklist

The following must work on the user's Windows machine. I cannot run the app here (no PySide6), but the code is verified to compile and the logic is traced.

### Application startup
- [ ] App launches without errors
- [ ] `py_compile` passes on all 6 changed files ✅ (verified in sandbox)
- [ ] No `Transcript()` flat constructor calls remain ✅ (grep verified)

### Transcription (V1 engines — transformers Whisper)
- [ ] Whisper + Diarization mode works
- [ ] Whisper Only mode works
- [ ] MOSS End-to-End mode works
- [ ] Pipeline returns `Conversation` object (not flat `Transcript`)
- [ ] `conversation.metadata.engine_name` is set
- [ ] `conversation.metadata.duration_seconds` is set
- [ ] `conversation.metadata.stage_timings` is populated

### Data preservation
- [ ] `seg_list` dicts contain `words` key (even if empty for V1 Whisper)
- [ ] `seg_list` dicts contain `language` key
- [ ] `seg_list` dicts contain `confidence` key (will be `None` for V1 Whisper)
- [ ] `results_store` preserves full segment dicts

### Export
- [ ] TXT export works (plain text)
- [ ] JSON export includes `words`, `language`, `confidence` fields
- [ ] SRT export includes speaker labels and timestamps
- [ ] VTT export includes speaker labels
- [ ] CSV export includes `language` and `confidence` columns
- [ ] Markdown export includes speaker labels and timestamps
- [ ] DOCX export includes speaker labels and timestamps

### Live mode
- [ ] Live mode starts (ASR only, no diarization)
- [ ] No "Diarization Not Active" warning dialog
- [ ] No per-chunk speaker labels
- [ ] Stop & Save works
- [ ] Live export works (TXT, SRT, JSON)

### Diagnostics
- [ ] Consistency check warnings appear in logs (if any issues)
- [ ] Speaker distribution logged (from V1 Pyannote diagnostics)
- [ ] No crashes on normal audio

### No regressions
- [ ] Settings page works (HF token, Test Token button)
- [ ] History page shows past transcriptions
- [ ] Diagnostics page runs checks
- [ ] Downloads page shows pipeline components
- [ ] Models page shows pipeline overview
- [ ] About page shows architecture

---

## 5. Validation Summary

### Issues found and fixed during validation

| Issue | File | Fix |
|-------|------|-----|
| JSON export missing `confidence` | `export_engine.py` | Added `"confidence": s.confidence` |
| CSV export missing `language` and `confidence` | `export_engine.py` | Added both columns |
| 2 early-return paths using flat `Transcript()` | `pipeline.py` | Changed to `Conversation()` + `ConversationMetadata()` |

### What passed

| Check | Result |
|-------|--------|
| All 7 fields survive pipeline | ✅ |
| Conversation is single source of truth | ✅ |
| Export reads from results_store (not QTableWidget) | ✅ |
| All export formats preserve available metadata | ✅ |
| No flat Transcript() calls remain | ✅ |
| All files compile | ✅ |
| Early return paths use Conversation | ✅ |
| Live mode diarization disabled | ✅ |
| Consistency checks log-only (not in model) | ✅ |

### What needs user testing

The sandbox cannot run PySide6, so the following must be verified on Windows:
1. App launches and all pages work
2. Transcription produces results with all fields
3. Export produces correct output (especially JSON with `words`, `language`, `confidence`)
4. Live mode works without diarization
5. No new crashes or warnings

---

## Recommendation

**M1 is ready for user validation.** All code-level checks pass. The 3 issues found during validation have been fixed. The application should be fully functional with the current V1 engines (transformers Whisper + wav2vec2 alignment + Pyannote).

Once the user confirms the app works on Windows, **M1 can be frozen as the new baseline.**
