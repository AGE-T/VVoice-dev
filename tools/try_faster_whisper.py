#!/usr/bin/env python3
"""
VibeVoice Studio — Phase 0: Technology Validation Script

This script validates faster-whisper on Windows:
1. Checks CTranslate2 GPU support
2. Loads faster-whisper model
3. Transcribes a test audio file
4. Reports speed, word timestamps, and quality

Usage:
    python tools/try_faster_whisper.py <audio_file>

Example:
    python tools/try_faster_whisper.py test_hungarian.mp3
"""
import sys
import os
import time
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def check_ctranslate2():
    """Check CTranslate2 installation and GPU support."""
    print("=" * 60)
    print("STEP 1: CTranslate2 GPU Check")
    print("=" * 60)
    try:
        import ctranslate2
        print(f"  CTranslate2 version: {ctranslate2.__version__}")
        cuda_count = ctranslate2.get_cuda_device_count()
        print(f"  CUDA devices: {cuda_count}")
        if cuda_count == 0:
            print("  ERROR: No CUDA devices found!")
            print("  CTranslate2 requires cuBLAS and cuDNN to be installed.")
            print("  See: https://github.com/SYSTRAN/faster-whisper#installation")
            return False
        print("  OK: GPU support available")
        return True
    except ImportError:
        print("  ERROR: CTranslate2 not installed")
        print("  Run: pip install faster-whisper")
        return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def check_faster_whisper():
    """Check faster-whisper installation."""
    print()
    print("=" * 60)
    print("STEP 2: faster-whisper Import Check")
    print("=" * 60)
    try:
        from faster_whisper import WhisperModel
        print("  OK: faster-whisper imported successfully")
        return True
    except ImportError as e:
        print(f"  ERROR: {e}")
        print("  Run: pip install faster-whisper")
        return False


def load_model():
    """Load the Whisper model via faster-whisper."""
    print()
    print("=" * 60)
    print("STEP 3: Model Loading")
    print("=" * 60)
    from faster_whisper import WhisperModel

    model_id = "openai/whisper-large-v3-turbo"
    cache_dir = os.path.join(
        os.environ.get("APPDATA", os.path.expanduser("~")),
        "VibeVoiceStudio", "models"
    )
    os.makedirs(cache_dir, exist_ok=True)

    print(f"  Model: {model_id}")
    print(f"  Device: cuda")
    print(f"  Compute type: int8")
    print(f"  Cache: {cache_dir}")
    print("  Loading (this may take a while on first run)...")

    start = time.time()
    model = WhisperModel(
        model_id,
        device="cuda",
        compute_type="int8",
        download_root=cache_dir,
    )
    elapsed = time.time() - start
    print(f"  OK: Model loaded in {elapsed:.1f}s")
    return model


def transcribe(model, audio_path):
    """Transcribe an audio file and report results."""
    print()
    print("=" * 60)
    print(f"STEP 4: Transcription Test")
    print("=" * 60)
    print(f"  File: {audio_path}")

    import librosa
    import numpy as np

    # Load audio
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    # Peak normalize
    max_val = np.abs(audio).max()
    if max_val > 0:
        audio = audio / max_val

    duration = len(audio) / sr
    print(f"  Duration: {duration:.1f}s")
    print(f"  Sample rate: {sr}Hz")
    print()

    # Transcribe with word timestamps
    print("  Transcribing with word_timestamps=True, vad_filter=True...")
    start = time.time()

    segments_gen, info = model.transcribe(
        audio,
        language="hu",  # Hungarian — change if testing other language
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        beam_size=5,
        condition_on_previous_text=True,
    )

    segments = list(segments_gen)
    elapsed = time.time() - start

    print()
    print(f"  RESULTS:")
    print(f"  Language: {info.language} ({info.language_probability*100:.1f}% confidence)")
    print(f"  Segments: {len(segments)}")
    print(f"  Time: {elapsed:.1f}s")
    print(f"  RTF: {elapsed/duration:.2f}x (lower = faster, <1 = real-time)")
    print()

    # Show first 5 segments with word timestamps
    print("  First 5 segments:")
    for i, seg in enumerate(segments[:5]):
        print(f"    [{seg.start:.1f}-{seg.end:.1f}] {seg.text}")
        if seg.words:
            for w in seg.words[:3]:
                print(f"      word: '{w.word}' [{w.start:.2f}-{w.end:.2f}] prob={w.probability:.2f}")
            if len(seg.words) > 3:
                print(f"      ... ({len(seg.words)} words total)")
        print()

    # Word timestamp quality check
    total_words = sum(len(s.words) for s in segments if s.words)
    words_with_timestamps = sum(
        1 for s in segments if s.words
        for w in s.words
        if w.start is not None and w.end is not None
    )
    print(f"  Word timestamps: {words_with_timestamps}/{total_words} words have start+end")

    # VRAM check
    try:
        import torch
        if torch.cuda.is_available():
            vram = torch.cuda.memory_allocated() / 1024**3
            vram_reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"  VRAM allocated: {vram:.2f} GB")
            print(f"  VRAM reserved: {vram_reserved:.2f} GB")
    except Exception:
        pass

    return {
        "duration": duration,
        "processing_time": elapsed,
        "rtf": elapsed / duration,
        "segments": len(segments),
        "language": info.language,
        "language_confidence": info.language_probability,
        "total_words": total_words,
        "words_with_timestamps": words_with_timestamps,
    }


def main():
    print()
    print("V" * 60)
    print("  VibeVoice Studio — Phase 0: Technology Validation")
    print("  faster-whisper + CTranslate2 on Windows")
    print("V" * 60)
    print()

    if len(sys.argv) < 2:
        print("Usage: python tools/try_faster_whisper.py <audio_file>")
        print("Example: python tools/try_faster_whisper.py test_hungarian.mp3")
        sys.exit(1)

    audio_path = sys.argv[1]
    if not os.path.exists(audio_path):
        print(f"ERROR: File not found: {audio_path}")
        sys.exit(1)

    # Step 1: CTranslate2 check
    if not check_ctranslate2():
        print("\nFAILED: CTranslate2 GPU not available")
        sys.exit(1)

    # Step 2: faster-whisper import
    if not check_faster_whisper():
        print("\nFAILED: faster-whisper not installed")
        sys.exit(1)

    # Step 3: Load model
    try:
        model = load_model()
    except Exception as e:
        print(f"\nFAILED: Model loading error: {e}")
        sys.exit(1)

    # Step 4: Transcribe
    try:
        results = transcribe(model, audio_path)
    except Exception as e:
        print(f"\nFAILED: Transcription error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Summary
    print()
    print("=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    print(f"  CTranslate2 GPU:     OK")
    print(f"  faster-whisper:      OK")
    print(f"  Model loaded:        OK")
    print(f"  Transcription:       OK ({results['segments']} segments)")
    print(f"  Word timestamps:     {results['words_with_timestamps']}/{results['total_words']}")
    print(f"  Speed:               {results['rtf']:.2f}x RTF ({results['processing_time']:.1f}s for {results['duration']:.1f}s audio)")
    print()

    # Gate 1 decision
    if results["words_with_timestamps"] > 0 and results["rtf"] < 1.0:
        print("  GATE 1: PASS — faster-whisper works with word timestamps and is fast")
        print("  Decision: Proceed with V2 migration (remove alignment stage)")
    elif results["words_with_timestamps"] > 0:
        print("  GATE 1: CONDITIONAL PASS — word timestamps work but speed is >1x RTF")
        print("  Decision: Proceed with migration, investigate speed later")
    else:
        print("  GATE 1: FAIL — no word timestamps produced")
        print("  Decision: Keep transformers Whisper + wav2vec2 alignment")

    print()
    print("Save this output for the benchmark document.")


if __name__ == "__main__":
    main()
