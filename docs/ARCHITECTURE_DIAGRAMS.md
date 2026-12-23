# VibeVoice Studio - Architecture Diagrams

> Single source of truth for the v1 architecture. Document only the current implementation.

## Overview

VibeVoice Studio is a PySide6/Qt desktop application for offline speech processing. The user interacts with a multi-page Qt UI (sidebar + `QStackedWidget`) backed by a **pipeline architecture** that runs entirely on the user's NVIDIA GPU — there is no CPU fallback and no network calls during inference.

The core of the system is the **Pipeline Orchestrator** (`pipeline/pipeline.py`), a sequential coordinator that drives five independent engine interfaces — `VadEngine`, `AsrEngine`, `AlignmentEngine`, `SpeakerEngine`, `ExportEngine`. No engine ever calls another engine; only the orchestrator coordinates execution order. Engines are loaded once via a thread-safe **EnginePool** singleton (`pipeline/engine_pool.py`) and cached across pipeline runs, saving 3–5 seconds of model loading on every run after the first.

The central design principle is the **mutable, progressively-enriched `TranscriptSegment`**. ASR creates the segment with text + approximate timestamps; Alignment refines the timestamps IN-PLACE; Speaker diarization adds speaker labels IN-PLACE. This avoids unnecessary object allocation for long recordings with hundreds of segments. The pipeline runs on a `QThread` worker (`PipelineWorker`) that emits Qt signals back to the UI for progress, status, and results. Three transcription modes map to fixed engine sets: `whisper_diarization` (full pipeline with Pyannote), `moss_e2e` (single-pass MOSS), and `whisper_only` (Whisper without diarization).

---

## 1. High Level Architecture

```mermaid
graph TB
    User["User"]

    subgraph UI["PySide6 UI Layer"]
        MW["MainWindow<br/>(sidebar + QStackedWidget)"]
        TP["TranscriptionPage<br/>(batch, 3 modes)"]
        LP["LivePage<br/>(real-time mic)"]
        Other["Other Pages<br/>(Models, History,<br/>Settings, Diagnostics…)"]
    end

    subgraph Worker["Background Thread"]
        PW["PipelineWorker QThread<br/>(mode-based engine selection,<br/>Qt signals)"]
    end

    subgraph Core["Pipeline Core"]
        ORCH["Pipeline Orchestrator<br/>(sequential stages,<br/>stage_timings, cancel)"]
        EP["EnginePool Singleton<br/>(thread-safe cache)"]
        PRE["AudioPreprocessor<br/>(load_file, resample,<br/>mono, normalize)"]
    end

    subgraph Engines["Pipeline Engines"]
        VAD["VAD Engine<br/>Silero v5 / pass-through"]
        ASR["ASR Engine<br/>Whisper Turbo / MOSS"]
        ALI["Alignment Engine<br/>wav2vec2 / pass-through"]
        SPK["Speaker Engine<br/>Pyannote 3.1 / pass-through"]
        EXP["Export Engine<br/>TXT/SRT/JSON/VTT/<br/>CSV/MD/DOCX"]
    end

    subgraph Support["Support Services"]
        HIST["HistoryStore<br/>(history.json)"]
        SET["SettingsStore<br/>(app_settings.json)"]
        DIAG["Diagnostics<br/>(GPU/system info)"]
        HF["HF Downloader<br/>(models + token)"]
    end

    User --> MW
    MW --> TP
    MW --> LP
    MW --> Other
    TP --> PW
    LP --> PW
    PW --> EP
    PW --> PRE
    PW --> ORCH
    EP --> VAD
    EP --> ASR
    EP --> ALI
    EP --> SPK
    ORCH --> VAD
    ORCH --> ASR
    ORCH --> ALI
    ORCH --> SPK
    TP --> EXP
    TP --> HIST
    TP --> SET
    EP --> HF
    DIAG --> EP
```

**Explanation.** The UI layer is purely Qt — `MainWindow` hosts a `Sidebar` plus a `QStackedWidget` that switches between 10 pages (Home, Transcription, Live, Models, Downloads, Export, History, Settings, Diagnostics, About). Only TranscriptionPage and LivePage drive the pipeline; both spawn a `PipelineWorker` `QThread`.

The `PipelineWorker` is the only bridge between the UI and the engine layer. It loads engines via the `EnginePool` singleton, builds a `Pipeline` orchestrator, and calls `process_file()` for each input file. The orchestrator never touches the UI directly — it communicates exclusively through a `ProgressCallback` and a `CancelToken`.

The `EnginePool` is the single gatekeeper for engine instances. It caches by `(mode, engine_type)` key, falls back to pass-through engines when a real engine fails to load (with the original error retained for UI display), and is shared by both Transcription and Live pages. Engines are unloaded only on explicit `unload_all()` (Settings → Clear Cache) or app exit.

Support services are decoupled: `HistoryStore` persists a JSON log of past transcriptions, `SettingsStore` stores user preferences, `HF Downloader` handles model downloads and the HuggingFace token, and the Diagnostics page reads GPU/system info via `utils/gpu.py` and `utils/system_info.py`.

---

## 2. Pipeline Flow

```mermaid
graph LR
    FILE["Audio File<br/>(mp3/wav/flac/mp4…)"]
    PRE["Preprocessor<br/>load_file + resample<br/>+ mono + normalize"]
    VAD["VAD Engine<br/>Silero → list of<br/>(start, end) tuples"]
    ASR["ASR Engine<br/>Whisper / MOSS<br/>→ list[TranscriptSegment]<br/>with text + approx ts"]
    ALI["Alignment Engine<br/>wav2vec2<br/>REFINES start/end/words<br/>IN-PLACE"]
    SPK["Speaker Engine<br/>Pyannote<br/>ADDS speaker label<br/>IN-PLACE"]
    BUILD["Transcript Builder<br/>(inline in Pipeline)<br/>join text + metadata"]
    TR["Transcript<br/>segments + full_text<br/>+ stage_timings"]
    UI["UI<br/>Transcript / Segments<br/>/ Stats tabs"]
    EXP["Export Engine<br/>TXT/SRT/JSON/VTT/<br/>CSV/MD/DOCX"]

    FILE --> PRE
    PRE --> VAD
    VAD --> ASR
    ASR -->|creates segments| ALI
    ALI -->|mutates in-place| SPK
    SPK -->|mutates in-place| BUILD
    BUILD --> TR
    TR --> UI
    UI --> EXP

    classDef mut fill:#1f2937,stroke:#f59e0b,stroke-width:2px,color:#fbbf24
    class ALI,SPK mut
```

**Explanation.** The pipeline is a strict left-to-right sequence. Audio enters as a file path, is normalized to `(N,) float32 mono @ 16kHz` by the `AudioPreprocessor`, then flows through five engine stages before becoming a final `Transcript`.

The two stages highlighted in amber — **Alignment** and **Speaker Diarization** — mutate `TranscriptSegment` objects IN-PLACE rather than returning a new list. This is intentional and documented in the `AlignmentEngine.align()` and `SpeakerEngine.diarize()` abstract method signatures: both methods return `None`, modifying the input `list[TranscriptSegment]` directly. This avoids allocating new segment objects for long recordings with hundreds of segments.

The VAD stage does not modify segments — it produces a list of `(start_seconds, end_seconds)` tuples. In v1 the ASR engine actually transcribes the full audio (not per-VAD-segment), and VAD's output is used for silence awareness and statistics. The `Transcript Builder` is not a separate class — it is inline code at the end of `Pipeline.process_file()` that joins segment texts into `full_text` and packages the final `Transcript` dataclass with `duration_seconds`, `processing_seconds`, `engine_name`, `source_file`, and `stage_timings`.

The `Export Engine` is invoked on-demand from the UI (not from the pipeline itself). It is instantiated directly by `TranscriptionPage._export_current()` — it does not go through the `EnginePool` because it has no model to load.

---

## 3. TranscriptSegment State Machine

```mermaid
stateDiagram-v2
    [*] --> Created
    Created: Created by ASR
    - text
    - start (approx)
    - end (approx)
    - language

    Created --> Transcribed: ASR returns segment list

    Transcribed --> Aligned: AlignmentEngine.align()
    Aligned: Refines timestamps IN-PLACE
    - precise start / end
    - words[] list added

    Aligned --> SpeakerAssigned: SpeakerEngine.diarize()
    SpeakerAssigned: Adds speaker label IN-PLACE
    - speaker = "Speaker N"

    SpeakerAssigned --> IncludedInTranscript: Pipeline builds Transcript
    IncludedInTranscript: Joined into full_text
    - stored in Transcript.segments

    IncludedInTranscript --> Displayed: UI shows in Tabs
    Displayed: Transcript / Segments / Stats tabs
    - stored in results_store dict

    Displayed --> Exported: MultiFormatExportEngine.export()
    Exported: Written to file
    - TXT/SRT/JSON/VTT/CSV/MD/DOCX

    Exported --> [*]

    Created --> Cancelled: CancelToken.is_cancelled
    Transcribed --> Cancelled: CancelToken.is_cancelled
    Aligned --> Cancelled: CancelToken.is_cancelled
    SpeakerAssigned --> Cancelled: CancelToken.is_cancelled
    Cancelled --> [*]: RuntimeError("cancelled")

    Created --> Errored: EngineRuntimeError
    Transcribed --> Errored: EngineRuntimeError
    Aligned --> Errored: EngineRuntimeError
    SpeakerAssigned --> Errored: EngineRuntimeError
    Errored --> [*]: file_error signal
```

**Explanation.** A `TranscriptSegment` is a mutable dataclass (`pipeline/types.py`) with fields `text`, `start`, `end`, `speaker`, `words`, `language`. It is created by the ASR engine's `transcribe()` method and then progressively enriched by later stages.

The state transitions are:

1. **Created → Transcribed.** `WhisperAsrEngine.transcribe()` (or `MossAsrEngine.transcribe()`) returns a `list[TranscriptSegment]`. Each segment has `text`, approximate `start`/`end` (from Whisper's `chunk_length_s=30` chunking or MOSS's single-pass output), and `language`.
2. **Transcribed → Aligned.** `Wav2Vec2AlignmentEngine.align()` mutates each segment IN-PLACE: refines `start`/`end` to character-position-derived timestamps and populates `words[]` with word-level timestamps (evenly distributed within the segment).
3. **Aligned → SpeakerAssigned.** `PyannoteSpeakerEngine.diarize()` mutates each segment IN-PLACE: sets `speaker` to a human-friendly label like `"Speaker 1"` by finding the diarization turn with maximum overlap with the segment's time range. `"SPEAKER_00"` from Pyannote becomes `"Speaker 1"`.
4. **SpeakerAssigned → IncludedInTranscript.** The `Pipeline` orchestrator joins all segment texts into `full_text` and constructs a `Transcript` dataclass that holds the segment list plus metadata.
5. **IncludedInTranscript → Displayed.** The `PipelineWorker.file_done` Qt signal carries `(filename, full_text, seg_list, stats)` to `TranscriptionPage._on_pipeline_file_done`, which stores it in `_results_store` and renders it in three tabs (Transcript / Segments / Statistics). Each segment is converted to a dict `{"start", "end", "text", "speaker"}` for the UI.
6. **Displayed → Exported.** When the user clicks an export button, `_export_current()` reconstructs `TranscriptSegment` objects from the UI table rows and passes them to `MultiFormatExportEngine.export()`.

Cancellation is checked between every stage via `CancelToken.is_cancelled` — if set, a `RuntimeError("Pipeline cancelled by user")` propagates out and the partial segments are discarded. Any `EngineRuntimeError` raised by an engine takes the segment list to the **Errored** state, and the worker emits `file_error(filename, error)`.

---

## 4. Application State Machine

```mermaid
stateDiagram-v2
    [*] --> Idle: App launched

    Idle --> LoadingModels: User clicks Start
    LoadingModels: EnginePool.get_vad/asr/<br/>alignment/speaker
    - first run: 3-5s
    - cached: instant

    LoadingModels --> LoadingAudio: all engines ready
    LoadingAudio: AudioPreprocessor.load_file
    - librosa.load + normalize

    LoadingAudio --> Preprocessing: audio + sr returned
    Preprocessing: Already done inside load_file
    - resample + mono + normalize

    Preprocessing --> RunningPipeline: audio is float32 16kHz mono
    RunningPipeline: Pipeline.process_file
    - VAD → ASR → Alignment → Speaker

    RunningPipeline --> BuildingTranscript: all stages complete
    BuildingTranscript: join segment texts
    - build Transcript dataclass

    BuildingTranscript --> DisplayingResults: file_done signal
    DisplayingResults: render in UI tabs
    - store in results_store
    - add HistoryEntry

    DisplayingResults --> Ready: results shown
    Ready: waiting for export
    - more files? loop back
    - export? go to Exporting

    Ready --> Exporting: User clicks export
    Exporting: MultiFormatExportEngine
    - TXT/SRT/JSON/VTT/CSV/MD/DOCX

    Exporting --> Ready: export done

    Ready --> LoadingModels: next file in queue
    Ready --> Completed: all files processed
    Completed --> [*]: finished_all signal

    LoadingModels --> Cancelled: user cancels
    LoadingAudio --> Cancelled: user cancels
    RunningPipeline --> Cancelled: user cancels
    Cancelled --> Ready: cleanup, keep engines cached

    LoadingModels --> Error: engine load fails
    LoadingAudio --> Error: file unreadable
    RunningPipeline --> Error: EngineRuntimeError
    Error --> Idle: file_error signal shown
```

**Explanation.** The application's macro-state machine is driven by `PipelineWorker.run()` and the UI signal handlers. The state lives in two places: the worker thread (engine loading + pipeline execution) and the UI thread (display, export, history).

- **Idle** — app launched, no work in flight. Engines may or may not be cached.
- **Loading Models** — `PipelineWorker.run()` calls `engine_pool.get_vad()`, `get_asr()`, `get_alignment()`, `get_speaker()` in sequence. First run takes 3–5 seconds (model download + GPU load); subsequent runs hit the cache and return in milliseconds. The worker emits `engine_status` with which engines loaded successfully vs. fell back to pass-through.
- **Loading Audio** — `AudioPreprocessor.load_file()` uses `librosa.load(path, sr=16000, mono=True)` then peak-normalizes to `[-1.0, 1.0]`.
- **Preprocessing** — in v1 this is folded into `load_file()` (resample + mono + normalize happen in one call). The separate `AudioPreprocessor.process()` static method exists for in-memory audio (e.g. live mic chunks).
- **Running Pipeline** — `Pipeline.process_file()` executes VAD → ASR → Alignment → Speaker in sequence. Cancellation is checked between stages via `CancelToken.is_cancelled`.
- **Building Transcript** — inline code at the end of `process_file()`: `full_text = " ".join(s.text for s in segments if s.text).strip()`, then constructs the `Transcript` dataclass.
- **Displaying Results** — `file_done(filename, text, segments, stats)` signal fires; `TranscriptionPage._on_pipeline_file_done()` updates the file row icon, stores the result in `_results_store`, populates the result selector, renders the three tabs, and adds a `HistoryEntry` to `HistoryStore`.
- **Ready** — waiting for the user to export or process the next file. The engines stay cached in `EnginePool` — they are NOT unloaded between runs.
- **Exporting** — `_export_current(fmt)` instantiates `MultiFormatExportEngine`, calls `export(segments, full_text, fmt)`, and writes the result to a file (or copies the temp DOCX file).
- **Completed** — `finished_all` signal fires after the last file; the worker exits but engines remain cached.
- **Cancelled** — when `cancel()` is called, `_cancel_token.cancel()` sets the flag; the next stage check raises `RuntimeError("cancelled")`. Engines are NOT unloaded (the `finally` block in `run()` only clears `self._pipeline = None`).
- **Error** — any exception during engine load or pipeline execution emits `file_error(filename, str(e))`; the user can dismiss the error and try again.

---

## 5. Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant TP as TranscriptionPage
    participant PW as PipelineWorker (QThread)
    participant P as Pipeline (Orchestrator)
    participant EP as EnginePool
    participant PRE as Preprocessor
    participant VAD as VAD Engine
    participant ASR as ASR Engine
    participant ALI as Alignment Engine
    participant SPK as Speaker Engine
    participant EXP as Export Engine

    U->>TP: select mode + add files + Start
    TP->>PW: new PipelineWorker(files, mode, language, hotwords)
    TP->>PW: start()

    Note over PW: ─── Load engines via cache ───
    PW->>EP: get_vad(mode)
    alt first run
        EP-->>PW: SileroVadEngine (loaded, 3-5s)
    else cached
        EP-->>PW: SileroVadEngine (instant)
    end
    PW->>EP: get_asr(mode)
    EP-->>PW: WhisperAsrEngine or MossAsrEngine
    PW->>EP: get_alignment(mode)
    alt mode == whisper_diarization
        EP-->>PW: Wav2Vec2AlignmentEngine
    else other modes
        EP-->>PW: PassthroughAlignmentEngine
    end
    PW->>EP: get_speaker(mode)
    alt mode == whisper_diarization
        EP-->>PW: PyannoteSpeakerEngine
    else other modes
        EP-->>PW: PassthroughSpeakerEngine
    end
    PW->>PW: Pipeline(vad, asr, alignment, speaker)

    Note over PW,P: ─── Per-file processing ───
    loop for each file
        PW->>PW: status.emit("Starting: filename")
        PW->>PRE: AudioPreprocessor.load_file(filepath)
        PRE-->>PW: audio (float32 16kHz mono), sr
        PW->>P: process_file(audio, sr, options, source_file, on_progress, cancel)
        P->>VAD: detect(audio, sr, cancel)
        VAD-->>P: list[(start, end), ...]
        P->>ASR: transcribe(audio, sr, options, cancel)
        ASR-->>P: list[TranscriptSegment] (text, approx ts)
        P->>ALI: align(segments, audio, sr, cancel)
        Note over ALI: mutates segments IN-PLACE<br/>refines start/end, adds words[]
        ALI-->>P: None
        P->>SPK: diarize(segments, audio, sr, cancel)
        Note over SPK: mutates segments IN-PLACE<br/>adds speaker label
        SPK-->>P: None
        P->>P: build Transcript (join texts, stage_timings)
        P-->>PW: Transcript
        PW->>TP: file_done(filename, full_text, segments, stats)
        TP->>TP: store in results_store, render tabs
        TP->>TP: add HistoryEntry to HistoryStore
    end

    PW->>TP: finished_all()

    Note over U,EXP: ─── Export (on user demand) ───
    U->>TP: click "Export SRT" (or other format)
    TP->>EXP: MultiFormatExportEngine().export(segments, text, "srt")
    EXP-->>TP: file contents (string)
    TP->>TP: write to disk
    TP->>U: confirmation log
```

**Explanation.** This sequence shows a complete transcription request from user click to displayed result. The key observations:

1. **Engine loading is decoupled from per-file processing.** The first call to `EnginePool.get_*()` loads the model (3–5s with status callbacks to the UI); subsequent calls return the cached instance in milliseconds. The `PipelineWorker.run()` method checks `engine_pool.is_cached(mode, et)` for each engine type and reports how many are already cached before loading the missing ones.

2. **`TranscriptSegment` is progressively enriched IN-PLACE.** Notice that steps 11 and 13 — `align()` and `diarize()` — both return `None`. The same `list[TranscriptSegment]` object that ASR created at step 10 is mutated directly by Alignment (adds `words[]`, refines `start`/`end`) and then by Speaker (adds `speaker`). By the time the Transcript is built at step 14, the segments already have all fields populated.

3. **The orchestrator is the only coordinator.** `Pipeline` calls each engine in sequence but engines never call each other. This makes it trivial to swap implementations (e.g. replace `Wav2Vec2AlignmentEngine` with `PassthroughAlignmentEngine` for `whisper_only` mode).

4. **Export is on-demand and synchronous.** `MultiFormatExportEngine` is instantiated directly by the UI when the user clicks an export button — it does not go through the `EnginePool` because it has no model to load (`is_ready()` always returns `True`). For DOCX it returns a temp file path instead of string content, and the UI copies that file to the user-chosen destination.

5. **Cancellation is cooperative.** The `CancelToken` is checked at the start of each pipeline stage in `Pipeline.process_file()`. If set, `RuntimeError("cancelled")` propagates up to the worker, which emits `file_error` and breaks out of the file loop.

---

## 6. EnginePool Lifecycle

```mermaid
flowchart TB
    REQ["Request Engine<br/>engine_pool.get_vad/asr/<br/>alignment/speaker(mode, status_cb)"]

    REQ --> KEY["Build cache key<br/>_key(mode, engine_type)<br/>e.g. 'whisper_diarization_speaker'<br/>(Whisper ASR normalized to 'whisper_asr')"]

    KEY --> LOCK["Acquire threading.Lock<br/>(thread-safe singleton)"]

    LOCK --> CACHED{"In _engines dict?"}

    CACHED -->|yes| READY{"is_ready()?"}
    READY -->|yes| REUSE["Reuse cached instance<br/>return (engine, impl_name)<br/>≈ 0ms"]
    READY -->|no, was unloaded| REMOVE["del _engines key<br/>(e.g. GPU error)"]
    REMOVE --> NEW

    CACHED -->|no| NEW["Instantiate new engine<br/>engine_factory()"]

    NEW --> INIT["initialize()<br/>validate deps (torch,<br/>transformers, pyannote)"]

    INIT --> LOAD["load()<br/>download model if needed<br/>move to GPU"]
    LOAD --> LOADOK{"load() succeeded?"}

    LOADOK -->|yes| STORE["Store in _engines[key]<br/>return (engine, 'silero'/'whisper'/...)"]
    LOADOK -->|no| FALLBACK{"Has fallback?"}

    FALLBACK -->|yes, VAD/Align/Speaker| FB["Create Passthrough*Engine<br/>store error + traceback<br/>in _fallback_errors"]
    FB --> FBSTORE["Cache fallback<br/>return (engine, 'pass-through')"]
    FALLBACK -->|no, ASR| RAISE["Re-raise EngineLoadError<br/>(ASR has no fallback)"]

    REUSE --> USE["Use<br/>vad.detect / asr.transcribe /<br/>alignment.align / speaker.diarize"]

    STORE --> USE
    FBSTORE --> USE

    USE --> KEEP["Engine stays cached<br/>NOT unloaded after pipeline run"]

    KEEP --> AGAIN["Next pipeline run?<br/>→ loop back to REQ<br/>(instant, cache hit)"]

    KEEP --> UNLOAD{"unload_all()<br/>called?"}
    UNLOAD -->|no, app keeps running| KEEP
    UNLOAD -->|yes: Clear Cache / app exit| ULALL["For each cached engine:<br/>engine.unload()<br/>clear _engines + _fallback_errors"]
    ULALL --> GONE["Next run loads from scratch<br/>(3-5s again)"]
```

**Explanation.** The `EnginePool` (`pipeline/engine_pool.py`) is a thread-safe singleton — one instance per process, shared by TranscriptionPage and LivePage. The `engine_pool` module-level singleton is imported by both pages.

**Cache key strategy.** Engines are keyed by `(mode, engine_type)` — for example `"whisper_diarization_speaker"`, `"moss_e2e_asr"`, `"whisper_diarization_alignment"`. One important exception: **Whisper ASR is shared** between `whisper_diarization` and `whisper_only` modes (both normalize to the key `"whisper_asr"`), so the user doesn't pay double the loading time when switching between those two modes.

**Reuse path (fast).** When an engine is in `_engines` and `is_ready()` returns `True`, the cached instance is returned immediately with no I/O. This is the path taken on every pipeline run after the first — the only cost is the lock acquisition and the `is_ready()` check (e.g. `self._pipeline is not None` for Whisper).

**Load path (slow, first run).** A new engine instance is created via `engine_factory()` (e.g. `SileroVadEngine()`), then `initialize()` validates dependencies, then `load()` downloads the model if needed (skipping HF HEAD requests via `local_files_only=True` first) and moves it to the GPU via `get_device()`.

**Fallback behavior.** VAD, Alignment, and Speaker engines have pass-through fallbacks (`PassthroughVadEngine`, `PassthroughAlignmentEngine`, `PassthroughSpeakerEngine`). If a real engine fails to load (e.g. missing HF token for Pyannote, missing `pyannote.audio` package), the fallback is cached instead and the original error + traceback is stored in `_fallback_errors` so the UI can show the real cause. **ASR has no fallback** — a load failure is fatal and raises `EngineLoadError` (you can't transcribe without an ASR engine).

**Cache invalidation.** The pool checks `is_ready()` on every reuse. If an engine was unloaded (e.g. by a GPU OOM that nulled the model reference), it is removed from the cache and reloaded from scratch on the next request. This makes the pool self-healing.

**Explicit unloading.** The pool does NOT unload engines between pipeline runs — this is a deliberate design choice documented in `PipelineWorker.run()`'s `finally` block. Engines stay resident in GPU memory until either (a) the user clicks "Clear Cache" in the Downloads page, which calls `engine_pool.unload_all()`, or (b) the app exits. This saves 3–5 seconds of model loading on every run after the first.

---

## 7. Object Flow

```mermaid
flowchart LR
    subgraph S1["Stage 1: Preprocess"]
        A1["AudioChunk<br/>numpy.ndarray (N,)<br/>float32, 16kHz, mono<br/>normalized to [-1, 1]"]
    end

    subgraph S2["Stage 2: VAD"]
        A2["Speech Segments<br/>list[tuple[float, float]]<br/>e.g. [(0.5, 3.2), (3.8, 7.1), ...]<br/>Silence removed"]
    end

    subgraph S3["Stage 3: ASR"]
        A3["TranscriptSegment (initial)<br/>text: str<br/>start: float (approx)<br/>end: float (approx)<br/>language: str<br/>speaker: None<br/>words: []"]
    end

    subgraph S4["Stage 4: Alignment"]
        A4["TranscriptSegment (aligned)<br/>+ start: refined<br/>+ end: refined<br/>+ words: list[dict]<br/>  [{text, start, end}, ...]"]
    end

    subgraph S5["Stage 5: Speaker"]
        A5["TranscriptSegment (final)<br/>+ speaker: str<br/>  e.g. 'Speaker 1'<br/>(all other fields unchanged)"]
    end

    subgraph S6["Stage 6: Build"]
        A6["Transcript<br/>segments: list[TranscriptSegment]<br/>full_text: str (joined)<br/>language: str|None<br/>duration_seconds: float<br/>processing_seconds: float<br/>engine_name: str<br/>source_file: str<br/>stage_timings: dict<br/>  {VAD: 0.5, ASR: 12.3, ...}<br/>created_at: ISO 8601"]
    end

    subgraph S7["Stage 7: UI"]
        A7["UI dict per segment<br/>{start, end, text, speaker}<br/>+ stats dict<br/>  {chars, words, rtf,<br/>   stage_timings, ...}"]
    end

    subgraph S8["Stage 8: Export"]
        A8["File contents<br/>TXT: plain text<br/>SRT: 00:00:01,000 --> 00:00:03,200<br/>JSON: {text, segments: [...]}<br/>VTT: WEBVTT + cues<br/>CSV: start,end,speaker,text<br/>MD: **Speaker** [00:01]: text<br/>DOCX: binary file path"]
    end

    A1 -->|Silero VAD| A2
    A2 -->|ASR transcribes| A3
    A3 -->|wav2vec2 align<br/>IN-PLACE| A4
    A4 -->|Pyannote diarize<br/>IN-PLACE| A5
    A5 -->|Pipeline builds| A6
    A6 -->|PipelineWorker.file_done| A7
    A7 -->|MultiFormatExportEngine| A8
```

**Explanation.** This diagram shows how data structures evolve through the pipeline. Each stage either creates a new structure or enriches the existing one with additional fields.

**Stage 1 — Preprocess.** `AudioPreprocessor.load_file(path)` returns `(audio, sample_rate)` where `audio` is a `numpy.ndarray` of shape `(N,)`, dtype `float32`, mono, resampled to 16 kHz, and peak-normalized to `[-1.0, 1.0]`. The same canonical form is used by every subsequent engine — no engine has to do its own resampling or dtype conversion (though most double-check defensively).

**Stage 2 — VAD.** `VadEngine.detect()` returns `list[tuple[float, float]]` — pairs of `(start_seconds, end_seconds)` for detected speech segments. Silero uses `threshold=0.5`, `min_silence_duration_ms=500`, `min_speech_duration_ms=250`, window of 512 samples (32ms). If no speech is detected, the entire audio is returned as one segment `[(0.0, duration)]` so ASR still gets a chance.

**Stage 3 — ASR.** `AsrEngine.transcribe()` creates the `TranscriptSegment` objects. Initial fields:
- `text` — the transcribed text (Whisper chunk text or MOSS segment text)
- `start`, `end` — approximate timestamps (Whisper's `chunk_length_s=30` chunking or MOSS's segment-level timestamps)
- `language` — detected or specified language code
- `speaker` — `None` (filled later by diarization)
- `words` — empty list `[]` (filled later by alignment)

**Stage 4 — Alignment.** `Wav2Vec2AlignmentEngine.align()` mutates each segment IN-PLACE:
- Refines `start` and `end` based on character-position matching against the wav2vec2 full transcription (heuristic, not full CTC — see "Known Limitations" in the engine docstring)
- Populates `words` with `list[dict]` where each dict is `{"text": str, "start": float, "end": float}` — words are evenly distributed within the segment's refined time range

**Stage 5 — Speaker.** `PyannoteSpeakerEngine.diarize()` mutates each segment IN-PLACE:
- Sets `speaker` to a human-friendly label like `"Speaker 1"`, `"Speaker 2"`, etc. (Pyannote's `"SPEAKER_00"` is converted by parsing the number and adding 1)
- Assignment is by **maximum time overlap** between the segment's `[start, end]` and each Pyannote speaker turn's `[turn.start, turn.end]`; midpoint matching is the fallback

**Stage 6 — Build.** The `Pipeline` orchestrator constructs the final `Transcript` dataclass:
- `segments` — the now-fully-enriched `list[TranscriptSegment]`
- `full_text` — `" ".join(s.text for s in segments if s.text).strip()`
- `language` — from `AsrOptions.language` if not `"auto"`, else `None`
- `duration_seconds` — `len(audio) / sample_rate`
- `processing_seconds` — wall-clock time from start of `process_file()` to Transcript construction
- `engine_name` — `self.asr.info.name` (e.g. `"Whisper Large V3 Turbo"` or `"MOSS Transcribe-Diarize"`)
- `source_file` — the original filename
- `stage_timings` — `dict` like `{"Voice Activity Detection": 0.5, "Speech Recognition": 12.3, "Alignment": 3.1, "Speaker Diarization": 4.2, "Building Transcript": 0.0}`
- `created_at` — `datetime.now().isoformat()`
- Derived properties: `char_count`, `word_count`, `segment_count`

**Stage 7 — UI.** `PipelineWorker.run()` converts each `TranscriptSegment` to a plain dict `{"start", "end", "text", "speaker"}` and packs metadata into a `stats` dict (filename, model name, mode, language, char/word counts, durations, RTF, stage_timings). These are emitted via the `file_done(filename, full_text, segments, stats)` Qt signal. `TranscriptionPage._on_pipeline_file_done()` stores them in `_results_store[item_id] = (filename, text, segments, stats)` and renders them in the three UI tabs.

**Stage 8 — Export.** When the user clicks an export button, `TranscriptionPage._export_current(fmt)` reconstructs `TranscriptSegment` objects from the UI table rows (start, end, speaker, text), then calls `MultiFormatExportEngine().export(segments, full_text, fmt)`. The output:
- **TXT** — `full_text` (plain joined text)
- **SRT** — `1\n00:00:01,000 --> 00:00:03,200\nSpeaker 1: text\n\n…`
- **JSON** — `{"text": "...", "segments": [{start, end, text, speaker, words, language}, ...]}`
- **VTT** — `WEBVTT\n\n00:00:01.000 --> 00:00:03.200\n<v Speaker 1>text\n\n…`
- **CSV** — `start,end,speaker,text\n0.0,3.2,Speaker 1,...`
- **MD** — `# Transcript\n---\n\n**Speaker 1** [00:00]: text\n\n…`
- **DOCX** — binary file written to a temp path (returned as a string path, copied to the user-chosen destination by the UI)

The export engine is the only stage that does NOT receive the `AudioChunk` — it works purely from the final `TranscriptSegment` list and `full_text` string.
