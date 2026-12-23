# Changes

## Unreleased (December 2026)

### New speech engine
- NVIDIA Canary 1B v2 is the only speech engine. It made the fewest errors on
  live Hungarian speech (`docs/AUDIT_2026-12.md`). 25 European languages, word
  times, language detection, translation to English.
- When the model gets stuck repeating itself, the piece is cut in two and run
  again.
- The progress bar moves during recognition.

### Fixed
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
- The PyTorch repair installs torch and torchaudio together, from a current
  package source for cards older than the RTX 50 series.

### Changed
- `run.bat` only checks for missing packages; it no longer upgrades pip or
  changes the global pip settings at every start.

### Removed
- Faster-Whisper (Large V3 Turbo) and CrisperWhisper, with the engine selector
  and the options that only they had (beam size, temperature, thresholds,
  hotwords, verbatim/intended, model size). Saved settings are migrated.
- Languages that Canary does not know, such as Japanese, Turkish or Serbian.
- Engines that could not be reached from the interface (MOSS, wav2vec2, Parakeet,
  the old Canary adapter, Moonshine, OWSM, Qwen3-ASR, FunASR, Ark, cloud,
  VibeVoice) and their packages.
