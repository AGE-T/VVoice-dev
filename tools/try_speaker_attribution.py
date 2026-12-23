#!/usr/bin/env python3
"""
VibeVoice Studio — Gate 2: Word-Level Speaker Attribution Validation

Tests whether faster-whisper word timestamps can be reliably combined
with Pyannote speaker turns to produce accurate word-level speaker attribution.

Usage:
    python tools/try_speaker_attribution.py <audio_file> [--min-speakers N] [--max-speakers N] [--language CODE]

Example:
    python tools/try_speaker_attribution.py meeting.mp3 --language hu --min-speakers 2 --max-speakers 3
"""
import sys
import os
import time
import json
import warnings

warnings.filterwarnings("ignore", message=".*torchcodec.*", category=UserWarning)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def load_faster_whisper():
    from faster_whisper import WhisperModel
    cache_dir = os.path.join(
        os.environ.get("APPDATA", os.path.expanduser("~")),
        "VibeVoiceStudio", "models_ct2"
    )
    os.makedirs(cache_dir, exist_ok=True)
    print("  Loading faster-whisper...")
    start = time.time()
    model = WhisperModel(
        "deepdml/faster-whisper-large-v3-turbo-ct2",
        device="cuda", compute_type="int8", download_root=cache_dir,
    )
    print(f"  OK: loaded in {time.time()-start:.1f}s")
    return model


def transcribe_with_words(model, audio_path, language="hu"):
    import librosa, numpy as np
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    mx = np.abs(audio).max()
    if mx > 0: audio = audio / mx
    duration = len(audio) / sr
    print(f"  Duration: {duration:.1f}s")
    print(f"  Transcribing (language={language})...")
    start = time.time()
    segments_gen, info = model.transcribe(
        audio, language=language, word_timestamps=True,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
        beam_size=5,
    )
    segments = list(segments_gen)
    elapsed = time.time() - start
    print(f"  OK: {len(segments)} segments in {elapsed:.1f}s (RTF={elapsed/duration:.2f}x)")
    all_words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                all_words.append({
                    "text": w.word.strip(),
                    "start": float(w.start) if w.start is not None else 0.0,
                    "end": float(w.end) if w.end is not None else 0.0,
                    "probability": float(w.probability) if w.probability is not None else 0.0,
                })
    print(f"  Total words: {len(all_words)}")
    return all_words, duration


def load_pyannote(min_speakers=None, max_speakers=None):
    from pyannote.audio import Pipeline
    import torch
    token = None
    token_file = os.path.join(
        os.environ.get("APPDATA", os.path.expanduser("~")),
        "VibeVoiceStudio", "hf_token.txt"
    )
    if os.path.exists(token_file):
        token = open(token_file, "r", encoding="utf-8").read().strip()
    if not token:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("  ERROR: No HF token found")
        sys.exit(1)
    print("  Loading Pyannote 3.1...")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
    pipeline.to(torch.device("cuda"))
    return pipeline


def diarize_audio(pipeline, audio_path, min_speakers=None, max_speakers=None):
    import torch, librosa, numpy as np
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    mx = np.abs(audio).max()
    if mx > 0: audio = audio / mx
    waveform = torch.from_numpy(audio).float().unsqueeze(0).to("cuda")
    params = {}
    if min_speakers: params["min_speakers"] = min_speakers
    if max_speakers: params["max_speakers"] = max_speakers
    print(f"  Running diarization (params={params})...")
    start = time.time()
    diarization = pipeline({"waveform": waveform, "sample_rate": 16000}, **params)
    turns = []
    if hasattr(diarization, "itertracks"):
        raw = list(diarization.itertracks(yield_label=True))
    elif hasattr(diarization, "speaker_diarization"):
        raw = list(diarization.speaker_diarization.itertracks(yield_label=True))
    elif hasattr(diarization, "to_annotation"):
        raw = list(diarization.to_annotation().itertracks(yield_label=True))
    else:
        raw = []
    for turn, _, speaker in raw:
        turns.append({"start": float(turn.start), "end": float(turn.end), "speaker": speaker})
    unique = sorted(set(t["speaker"] for t in turns))
    print(f"  OK: {len(turns)} turns, {len(unique)} speakers in {time.time()-start:.1f}s")
    return turns


def assign_speakers_to_words(words, speaker_turns):
    assigned = []
    unassigned = 0
    for word in words:
        best_speaker = None
        best_overlap = 0.0
        for turn in speaker_turns:
            overlap = max(0.0, min(word["end"], turn["end"]) - max(word["start"], turn["start"]))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn["speaker"]
        if best_speaker is None:
            mid = (word["start"] + word["end"]) / 2.0
            for turn in speaker_turns:
                if turn["start"] <= mid <= turn["end"]:
                    best_speaker = turn["speaker"]
                    break
        if best_speaker is None:
            unassigned += 1
            best_speaker = "UNKNOWN"
        if best_speaker.startswith("SPEAKER_"):
            num = int(best_speaker.replace("SPEAKER_", ""))
            best_speaker = f"Speaker {num + 1}"
        assigned.append({**word, "speaker": best_speaker})
    if unassigned > 0:
        print(f"  WARNING: {unassigned} words unassigned")
    return assigned


def build_conversation(assigned_words):
    utterances = []
    current_speaker = None
    current_words = []
    for word in assigned_words:
        if word["speaker"] != current_speaker:
            if current_words:
                utterances.append({
                    "speaker": current_speaker,
                    "text": " ".join(w["text"] for w in current_words),
                    "start": current_words[0]["start"],
                    "end": current_words[-1]["end"],
                    "word_count": len(current_words),
                })
            current_speaker = word["speaker"]
            current_words = [word]
        else:
            current_words.append(word)
    if current_words:
        utterances.append({
            "speaker": current_speaker,
            "text": " ".join(w["text"] for w in current_words),
            "start": current_words[0]["start"],
            "end": current_words[-1]["end"],
            "word_count": len(current_words),
        })
    return utterances


def main():
    print("\n" + "V"*60)
    print("  VibeVoice Studio — Gate 2: Word-Level Speaker Attribution")
    print("V"*60 + "\n")

    if len(sys.argv) < 2:
        print("Usage: python tools/try_speaker_attribution.py <audio_file> [--min-speakers N] [--max-speakers N] [--language CODE]")
        sys.exit(1)

    audio_path = sys.argv[1]
    if not os.path.exists(audio_path):
        print(f"ERROR: File not found: {audio_path}")
        sys.exit(1)

    min_sp = max_sp = None
    language = "hu"
    for i, arg in enumerate(sys.argv[2:], 2):
        if arg == "--min-speakers" and i+1 < len(sys.argv): min_sp = int(sys.argv[i+1])
        elif arg == "--max-speakers" and i+1 < len(sys.argv): max_sp = int(sys.argv[i+1])
        elif arg == "--language" and i+1 < len(sys.argv): language = sys.argv[i+1]

    print(f"  Audio: {audio_path}")
    print(f"  Language: {language}, Min: {min_sp or 'auto'}, Max: {max_sp or 'auto'}")

    print("\n" + "="*60 + "\nSTEP 1: faster-whisper transcription\n" + "="*60)
    model = load_faster_whisper()
    words, duration = transcribe_with_words(model, audio_path, language)

    print("\n" + "="*60 + "\nSTEP 2: Pyannote diarization\n" + "="*60)
    pipeline = load_pyannote(min_sp, max_sp)
    turns = diarize_audio(pipeline, audio_path, min_sp, max_sp)

    print("\n" + "="*60 + "\nSTEP 3: Word-level speaker attribution\n" + "="*60)
    assigned = assign_speakers_to_words(words, turns)

    print("\n" + "="*60 + "\nSTEP 4: Build conversation\n" + "="*60)
    utterances = build_conversation(assigned)
    print(f"  {len(utterances)} utterances from {len(assigned)} words")

    print("\n" + "="*60 + "\nCONVERSATION PREVIEW (first 10)\n" + "="*60)
    for u in utterances[:10]:
        print(f"  [{u['start']:.1f}-{u['end']:.1f}] {u['speaker']}: {u['text'][:100]}")
        print()

    # Analysis
    from collections import Counter
    spk_words = Counter(w["speaker"] for w in assigned)
    unassigned = sum(1 for w in assigned if w["speaker"] == "UNKNOWN")
    avg_len = sum(u["word_count"] for u in utterances) / len(utterances) if utterances else 0

    print("="*60 + "\nGATE 2 DECISION\n" + "="*60)
    checks = [
        ("All words assigned", "✅ PASS" if unassigned == 0 else f"⚠️ PARTIAL ({unassigned} unassigned)"),
        ("Multiple speakers", f"✅ PASS ({len(spk_words)} speakers)" if len(spk_words) >= 2 else "❌ FAIL"),
        ("Conversation readable", f"✅ PASS (avg {avg_len:.1f} words/utt)" if 3 <= avg_len <= 50 else f"⚠️ MARGINAL"),
    ]
    for name, result in checks:
        print(f"  {name}: {result}")
    has_fail = any("FAIL" in r for _, r in checks)
    print(f"\n  GATE 2: {'❌ FAIL' if has_fail else '✅ PASS'}")

    output_path = os.path.splitext(audio_path)[0] + "_gate2.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"words": assigned, "utterances": utterances, "speaker_turns": turns}, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved to: {output_path}")


if __name__ == "__main__":
    main()
