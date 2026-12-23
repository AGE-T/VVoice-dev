# Changes

## 2.0.0 (December 2026)

### An application of its own
- `VibeVoice Studio.exe` and an installer (English, Hungarian) that contains
  everything, the models too. No Python, no packages, no FFmpeg, no download, no
  Hugging Face account; it works without the internet from the first start.
- PyTorch is gone. The models run in ONNX Runtime with DirectML: a 100-minute
  recording takes 109 seconds instead of 294 on an RTX 5070, with the same text
  (97.8 % of the words; the old engine differed from itself as much when the
  number format changed) and the same speakers. The program without the models is
  274 MB instead of 6.2 GB.
- Any graphics card with DirectX 12 should work, not only NVIDIA; without one the
  processor does the work, slowly. Tried on NVIDIA only.
- Videos are read by the FFmpeg libraries of Qt.
- Whoever speaks first is Speaker 1.
- A second start shows the open window. Problems are written to
  `%APPDATA%\VibeVoiceStudio\vibevoice.log`; the transcripts never are.
- The computer check shows what matters: model files, graphics card, a trial
  run, microphone, videos, folder of the transcripts.

### New look
- The colours, fonts and buttons of GUINEO: dark panels over a coloured
  background, lavender for what is chosen, orange for the main button. Files and
  Live have the same row of buttons.

### New speech engine
- NVIDIA Canary 1B v2 is the only speech engine. It made the fewest errors on
  live Hungarian speech (`docs/AUDIT_2026-12.md`). 25 European languages, word
  times, language detection, translation to English.
- When the model gets stuck repeating itself, the piece is cut in two and run
  again.
- The progress bar moves during recognition.

### Simpler interface
- Four pages instead of ten: Files, Live, History, Settings. The computer check
  and the licenses open from Settings.
- The transcript looks the same everywhere: paragraphs by speaker with times,
  and one "Save as..." and "Copy text" button. Speakers can be renamed or joined;
  the names are kept in the History.
- Live: "Surroundings" (quiet, normal, noisy) and "New text appears" replace the
  chunking, threshold and duration numbers. When somebody speaks without a pause,
  text appears after 10, 20 or 30 seconds; it was always 30.
- Files: one "Speakers" choice replaces the minimum and maximum; one progress bar
  per file.
- Settings that did nothing are gone (theme, interface language, GPU choice, CPU
  fallback, FFmpeg path, updates, telemetry, default export format and folder).

### Better text after a live recording
- After Stop the whole recording is written down again the way a file is, and
  replaces the live text. Closing the application skips this.

### Fixed
- Live: the chosen microphone is used; it always recorded from the default one.
  The list is refreshed, and headsets are listed. A missing microphone gives a
  clear message.
- "Reopen" in the History showed nothing; the transcript now opens there.
- CSV files show accents correctly in Excel.
- Cancel works during recognition.
- A failed Pyannote load is retried and reported on every run.
- Live: minimising or changing page no longer stops the recording; closing the
  window asks first; recordings are kept in the Music folder, not in Temp;
  times follow the recording.
- Queue: finished files are not transcribed again; files with the same name are
  kept apart; cancelled and partial results are marked.
- History and settings are saved atomically; a damaged file is set aside.
- Exported times above one hour.
- "Open Folder" in Settings.
- The Live page scrolls in a small window; its settings no longer overlap.

### Removed
- The Hugging Face token, the model download and the choice of model folder.
- PDF export: it needed a package that was never installed. Word can save as PDF.
- Fixed-interval recognition and automatic pause on the Live page.
- Faster-Whisper (Large V3 Turbo) and CrisperWhisper, with the engine selector
  and the options that only they had (beam size, temperature, thresholds,
  hotwords, verbatim/intended, model size). Saved settings are migrated.
- Languages that Canary does not know, such as Japanese, Turkish or Serbian.
- Engines that could not be reached from the interface (MOSS, wav2vec2, Parakeet,
  the old Canary adapter, Moonshine, OWSM, Qwen3-ASR, FunASR, Ark, cloud,
  VibeVoice) and their packages.
