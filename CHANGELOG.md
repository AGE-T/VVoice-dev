# Changes

## Unreleased (December 2026)

### Fixed
- Normal Hungarian speech no longer triggers Whisper's repeated retries
  (compression threshold 1.35 -> 2.4; the old saved value is migrated).
- Audio over 30 minutes is cut at a pause, without lost or doubled text.
- The "previous text as context" switch now has an effect, and is on by default:
  without it Whisper Turbo skips sentences in long recordings.
- Cancel works during recognition.
- CrisperWhisper detects the language instead of assuming English, and returns
  sentence-sized segments with real times.
- A failed Pyannote load is retried and reported on every run.
- Live: minimising or changing page no longer stops the recording; closing the
  window asks first; recordings are kept in the Music folder, not in Temp;
  times follow the recording.
- Queue: finished files are not transcribed again; files with the same name are
  kept apart; cancelled and partial results are marked.
- History and settings are saved atomically; a damaged file is set aside.
- Exported times above one hour.
- "Open Folder" in Settings.
- The PyTorch repair installs torch and torchaudio together, from a current
  package source for cards older than the RTX 50 series.

### Changed
- `run.bat` only checks for missing packages; it no longer upgrades pip or
  changes the global pip settings at every start.

### Removed
- Engines that could not be reached from the interface (MOSS, wav2vec2, Parakeet,
  Canary, Moonshine, OWSM, Qwen3-ASR, FunASR, Ark, cloud, VibeVoice) and their
  packages.
