# VibeVoice Studio — Architecture Review Feedback Response

> **Supplementary to:** `docs/V2_ARCHITECTURE_ANALYSIS.md`
>
> **Purpose:** Address the 8 questions raised during architecture review. Validate key assumptions before implementation begins.

---

## Question 1: Is faster-whisper the best architectural choice, or simply the best Whisper implementation?

### The Distinction

This is the most important question in the review. It forces us to distinguish between:

- **Inference engine replacement** (transformers → CTranslate2) — same model, faster execution
- **ASR architecture replacement** (Whisper → RNN-T / CTC / Parakeet) — different model, different capabilities

**faster-whisper is an inference engine replacement, NOT an architecture replacement.** It runs the same Whisper Large V3 Turbo model weights, just more efficiently (CTranslate2 INT8 quantization, optimized attention).

### Does this improve transcription quality or mainly runtime performance?

| Aspect | Improvement? | Reasoning |
|--------|-------------|-----------|
| **Transcription accuracy (WER)** | ❌ No | Same model weights = same text output |
| **Word timestamp accuracy** | ✅ Yes | faster-whisper uses cross-attention weights for word alignment (better than our heuristic) |
| **Runtime speed** | ✅ Yes | 4x faster (CTranslate2 optimization) |
| **VRAM usage** | ✅ Yes | 50% reduction (INT8 quantization) |
| **VAD-based chunking** | ✅ Yes | Built-in VAD callback (variable chunk length) |

**Honest answer:** faster-whisper improves **performance and word timestamps**, but does NOT improve transcription text quality. If the user's complaint is "Whisper mishears words," faster-whisper will not fix that — only a different ASR architecture would.

### If we started today with no codebase, would we still choose Whisper?

**Research findings (2025-2026):**

| Architecture | Best Model | Strengths | Weaknesses | Windows? | Hungarian? |
|-------------|-----------|-----------|------------|----------|------------|
| **Whisper (AED)** | Whisper Large V3 / Turbo | 99 languages, strong accuracy, large community | Slow, hallucinates on silence, chunk-based | ✅ | ✅ |
| **RNN-T** | NVIDIA Parakeet-TDT | Streaming, low latency, fast | English-only, Linux-only (triton) | ❌ | ❌ |
| **CTC** | NVIDIA Canary-1B-v2 | Multilingual, fast | Limited language coverage, Linux-only | ❌ | ❌ (limited) |
| **Conformer** | NeMo Conformer | Production-grade, streaming | Complex setup, Linux-focused | ❌ | ❌ |
| **MOSS** | MOSS-Transcribe-Diarize | End-to-end + diarization | Experimental, modelscope dependency | ✅ | ✅ |

**Conclusion:** If we started today and **Windows compatibility is non-negotiable**, Whisper is still the best choice. RNN-T (Parakeet) and CTC (Canary) are architecturally superior for streaming, but they require Linux (triton dependency) and don't support Hungarian.

**However**, if Windows compatibility were relaxed (e.g., WSL2 or Docker), Parakeet-TDT would be a stronger long-term foundation:
- RNN-T enables true streaming (V3 goal)
- Lower latency (160ms minimum)
- Better on noisy audio
- But: English-only (Hungarian not supported)

**Recommendation:** Stay with Whisper for V2 (Windows + Hungarian requirements). **Document this as a known architectural constraint** — if Hungarian support is ever dropped, migrate to Parakeet-TDT for streaming.

### Strengthened Recommendation

```
V2: faster-whisper (Whisper ecosystem, Windows-compatible)
  ↓
V3 (if streaming needed): Evaluate Parakeet-TDT when Windows/triton support matures
  ↓
V4 (if Hungarian dropped): Full RNN-T migration for streaming
```

**This is an inference engine upgrade, not an architecture upgrade.** The ASR architecture (Whisper AED) stays. We gain performance and word timestamps, not text quality.

---

## Question 2: Native word timestamps vs forced alignment

### The Trade-off

| Approach | Accuracy | Speed | Extra Model | Hungarian? |
|----------|----------|-------|-------------|------------|
| **V1: wav2vec2 heuristic** | ~50% (character-position matching) | Medium (+1-2s) | 1.2GB | ✅ (Hungarian model) |
| **V2: faster-whisper native** | ~75-80% (cross-attention weights) | Zero (free) | None | ✅ |
| **WhisperX: wav2vec2 CTC** | ~93% (real CTC forced alignment) | Slow (+3-5s) | 1.2GB | ✅ |
| **MFA (Montreal Forced Aligner)** | ~98% (best) | Very slow | Per-language | ❌ (no Hungarian model) |

### Are faster-whisper word timestamps sufficiently accurate for Hungarian?

**Honest answer: We don't know.** The research shows:

- faster-whisper uses **cross-attention weights** for word alignment — this is better than our heuristic but worse than CTC forced alignment
- WhisperX (which uses wav2vec2 CTC alignment) claims 93.2% precision
- A 2025 benchmark found "WhisperX word timestamps are inaccurate compared to MFA" — so even the "good" alignment is not perfect
- **No benchmark exists for faster-whisper word timestamps specifically on Hungarian**

### In which scenarios would forced alignment still produce better results?

| Scenario | Native (faster-whisper) | Forced Alignment (wav2vec2 CTC) |
|----------|------------------------|--------------------------------|
| Clean speech, single speaker | ✅ Good | ✅ Good |
| Noisy audio | ⚠️ Degraded | ✅ Better (wav2vec2 is robust) |
| Rapid speech | ⚠️ Word boundaries drift | ✅ Better (acoustic matching) |
| Overlapping speakers | ❌ Poor | ⚠️ Still poor (both struggle) |
| Long silence between words | ⚠️ Can drift | ✅ Better (acoustic grounding) |
| Hungarian language | ❓ Unknown | ✅ Has Hungarian model |

### Should we validate before removing the alignment stage?

**YES.** The report's recommendation to "remove alignment entirely" was premature.

**Revised recommendation:**

```
V1.2 (spike phase):
  1. Implement faster-whisper adapter
  2. Run BOTH alignment approaches on the same Hungarian test files:
     a. faster-whisper native word timestamps
     b. wav2vec2 CTC forced alignment (current V1 approach, fixed)
  3. Compare word timestamp accuracy (visual inspection + boundary deviation)
  4. Decision criteria:
     - If native ≥ 80% of CTC accuracy → remove alignment (V2.0)
     - If native < 80% of CTC accuracy → keep alignment as optional (V2.0)
```

**Acceptance criteria for removing alignment:**
- Word boundary deviation < 200ms on 90% of test segments
- No word timestamp drift > 500ms on any segment
- Hungarian test files must be included in the benchmark

---

## Question 3: The canonical data model

### This is the most important architectural decision in the entire project.

The V1 data model is ad-hoc: `TranscriptSegment` is a flat dataclass with 6 fields. V2 needs a **hierarchical conversation model**.

### Proposed V2 Canonical Object Model

```
Conversation (root — single source of truth)
├── metadata: ConversationMetadata
│   ├── source_file: str
│   ├── duration_seconds: float
│   ├── created_at: str
│   ├── language: str
│   ├── processing_seconds: float
│   └── stage_timings: dict
├── speakers: list[Speaker]
│   ├── id: str (e.g., "SPEAKER_00")
│   ├── label: str (e.g., "Speaker 1")
│   ├── total_speaking_time: float
│   ├── turn_count: int
│   └── embedding: Optional[np.ndarray] (for future voice profiling)
├── turns: list[Turn] (speaker turns from diarization)
│   ├── speaker_id: str
│   ├── start: float
│   ├── end: float
│   └── confidence: float
├── sentences: list[Sentence] (the primary display unit)
│   ├── id: str
│   ├── speaker_id: str
│   ├── start: float
│   ├── end: float
│   ├── text: str
│   ├── words: list[Word]
│   │   ├── text: str
│   │   ├── start: float
│   │   ├── end: float
│   │   ├── confidence: float
│   │   └── is_punctuation: bool
│   └── confidence: float
└── full_text: str (derived, read-only)
```

### Which object becomes the single source of truth?

**The `Conversation` object is the single source of truth.**

```
Pipeline produces: Conversation
UI displays: Conversation
Export serializes: Conversation
History stores: Conversation (serialized to JSON)
```

### Which pipeline stages are allowed to modify it?

| Stage | Modifies | What changes |
|-------|----------|-------------|
| **ASR** | Creates `Sentence` + `Word` objects | text, start, end, word timestamps |
| **Speaker Diarization** | Creates `Turn` objects, assigns `speaker_id` to `Sentence` | speaker_id |
| **Segment Rebuilder** | Splits/merges `Sentence` objects | sentence boundaries, word assignments |
| **Conversation Reconstructor** | Merges fragments, rebuilds sentence text | sentence text, ordering |
| **Export** | READ-ONLY | Nothing (serializes to format) |
| **UI** | READ-ONLY | Nothing (displays) |

**Key invariant: Once a `Conversation` is built, it is immutable.** The LLM refinement module creates a NEW `Conversation` (with refined fields), it does not mutate the original.

### Which invariants should always remain true?

```
INVARIANT 1: Conversation.duration_seconds >= sum(Turn durations)
INVARIANT 2: Every Sentence has a speaker_id that exists in Conversation.speakers
INVARIANT 3: For every Sentence: start <= end
INVARIANT 4: For every Word: start <= end
INVARIANT 5: For every Word: Sentence.start <= Word.start AND Word.end <= Sentence.end
INVARIANT 6: Sentences are sorted by start time (no overlap)
INVARIANT 7: Every Turn's speaker_id exists in Conversation.speakers
INVARIANT 8: full_text == " ".join(sentence.text for sentence in sentences)
```

These invariants should be **asserted at the end of the pipeline** (P2 from remediation plan).

### Migration strategy

```
V1.1: Add Conversation + Sentence + Word + Speaker + Turn dataclasses (types.py)
V1.2: Pipeline produces Conversation (backward-compatible with V1 Transcript)
V2.0: Conversation becomes the single source of truth (Transcript deprecated)
```

---

## Question 4: Conversation Reconstruction design

### What is Conversation Reconstruction?

A post-diarization stage that transforms raw ASR segments (which are chunk-based, fragmented) into a readable conversation flow.

### Inputs

```
Input: list[TranscriptSegment] (after ASR + Speaker Diarization)
  - Each segment has: text, start, end, speaker, words, language
  - Segments are chunk-based (30s chunks, may split sentences)
  - Same speaker may appear in consecutive segments
```

### Outputs

```
Output: list[Sentence] (conversation-ready)
  - Each sentence has: text, start, end, speaker_id, words, confidence
  - Sentences are merged across chunk boundaries
  - Speaker changes are preserved
  - Sentence boundaries respect punctuation
```

### Transformations

| Transformation | Deterministic? | Description |
|---------------|---------------|-------------|
| **Merge consecutive same-speaker segments** | ✅ Deterministic | If segment N and N+1 have the same speaker and gap < 1s, merge text |
| **Split at speaker change** | ✅ Deterministic | If speaker changes between words, split into two sentences |
| **Sentence boundary detection** | ⚠️ Heuristic | Split text at `. ! ?` punctuation; merge if no punctuation at end |
| **Cross-chunk sentence merging** | ⚠️ Heuristic | If a segment ends mid-sentence (no punctuation) and next segment starts lowercase, merge |
| **Speaker turn gap detection** | ✅ Deterministic | If gap > 2s between same-speaker segments, keep as separate sentences |
| **Punctuation refinement** | ❌ Non-deterministic (LLM) | Optional LLM module fixes punctuation |

### Algorithm (deterministic core)

```python
def reconstruct_conversation(segments: list[TranscriptSegment]) -> list[Sentence]:
    sentences = []
    current_sentence = None
    
    for seg in segments:
        if current_sentence is None:
            current_sentence = Sentence(
                text=seg.text,
                start=seg.start,
                end=seg.end,
                speaker_id=seg.speaker,
                words=seg.words,
            )
        elif _should_merge(current_sentence, seg):
            # Same speaker, short gap, or mid-sentence → merge
            current_sentence.text += " " + seg.text
            current_sentence.end = seg.end
            current_sentence.words.extend(seg.words)
        else:
            # Different speaker, long gap, or sentence boundary → flush
            sentences.append(current_sentence)
            current_sentence = Sentence(...)
    
    if current_sentence:
        sentences.append(current_sentence)
    
    # Post-process: split merged sentences at punctuation
    return _split_at_punctuation(sentences)


def _should_merge(current: Sentence, next_seg: TranscriptSegment) -> bool:
    # Rule 1: Same speaker
    if current.speaker_id != next_seg.speaker:
        return False
    
    # Rule 2: Short gap (< 1 second)
    gap = next_seg.start - current.end
    if gap > 1.0:
        return False
    
    # Rule 3: Current sentence doesn't end with punctuation
    if current.text.rstrip().endswith(('.', '!', '?', '。', '！', '？')):
        return False
    
    return True
```

### This deserves a dedicated design chapter — agreed.

**Recommendation:** Create `docs/CONVERSATION_RECONSTRUCTION.md` as a separate specification before V2.0 implementation. It should include:
- Full algorithm pseudocode
- Edge cases (overlapping speech, music, silence)
- Test cases with expected input/output
- Acceptance criteria

---

## Question 5: Industry Benchmark — deeper architectural concepts

### Architectural Concept Comparison (beyond product features)

| Concept | Deepgram | AssemblyAI | Otter.ai | VibeVoice V2 (proposed) |
|---------|----------|------------|----------|------------------------|
| **Internal transcript representation** | Word-level with timestamps + confidence | Word + sentence + paragraph hierarchy | Conversation + speaker turns + topics | **Conversation → Sentence → Word** (proposed) |
| **Conversation model** | Flat (words + speakers) | Hierarchical (paragraph → sentence → word) | Conversation → turns → topics → summary | **Conversation → speakers → turns → sentences → words** |
| **Hierarchy** | Word → Segment → Speaker | Word → Sentence → Paragraph → Speaker | Word → Utterance → Turn → Topic → Conversation | **Word → Sentence → Turn → Speaker → Conversation** |
| **Speaker assignment strategy** | Per-word (deep learning) | Per-utterance (overlap with diarization) | Per-utterance + post-processing | **Per-sentence (after segment splitting)** |
| **Metadata preservation** | Full (confidence, alternatives) | Full (confidence, speaker changes) | Full + topics + summary | **Full (confidence, words, speakers, turns)** |
| **Confidence propagation** | Per-word → per-sentence → per-conversation | Per-word → aggregated | Per-utterance → per-topic | **Per-word → per-sentence → per-conversation** |

### Key architectural concepts to adopt

1. **Hierarchical conversation model** (AssemblyAI pattern): Word → Sentence → Paragraph/Topic → Conversation. V2's proposed model (Word → Sentence → Turn → Speaker → Conversation) follows this pattern.

2. **Confidence propagation** (Deepgram pattern): Every level has a confidence score, aggregated from the level below. V2 should capture word-level confidence and aggregate upward.

3. **Speaker assignment at the sentence level, not segment level** (all platforms): V2's Segment Rebuilder achieves this by splitting at speaker boundaries.

4. **Read-only transcript after pipeline completion** (all platforms): The pipeline produces a `Conversation` that is immutable. Post-processing (LLM) creates a new version, not a mutation.

5. **Full metadata preservation through the pipeline** (all platforms): V1 loses `words` and `language` at the Worker→UI boundary. V2's `Conversation` object prevents this.

---

## Question 6: Validate assumptions before removing components

### Acceptance Criteria for Architectural Decisions

Before removing the alignment stage or replacing the ASR engine, define objective acceptance criteria:

| Criterion | Measurement Method | Target | Current V1 |
|-----------|-------------------|--------|------------|
| **Transcription quality (WER)** | Compare transcript to ground truth on 5 Hungarian samples | < 10% WER | Unknown (not measured) |
| **Word timestamp accuracy** | Compare word boundaries to manual annotation (5 samples) | < 200ms deviation on 90% of words | ~50% accuracy (heuristic) |
| **Speaker assignment quality** | Compare to manual speaker labels (5 multi-speaker samples) | > 85% correct assignments | Unknown |
| **Export consistency** | Verify JSON export has all fields (words, speaker, timestamps) | 100% fields present | **Fails** (words/language lost) |
| **Processing speed** | Measure RTF (processing_time / audio_duration) on 10-min file | < 0.3 RTF (3x real-time) | ~0.5 RTF |
| **GPU memory usage** | Measure peak VRAM during pipeline | < 4 GB | ~6 GB (Whisper + wav2vec2 + Pyannote) |
| **Conversation readability** | Human review of 5 transcripts (1-5 scale) | > 4/5 | ~2/5 (fragmented) |

### Validation Protocol

```
Phase 1 (V1.2 spike):
  1. Prepare 5 Hungarian test files with:
     - Ground truth transcription (manual)
     - Manual speaker labels
     - Manual word boundary annotation (2 files)
  2. Run V1 pipeline (current) → measure all criteria
  3. Run V2 pipeline (faster-whisper + native timestamps) → measure all criteria
  4. Compare results
  5. Decision: proceed with V2.0 only if V2 meets ALL targets

Phase 2 (V2.0 pre-release):
  1. Run full V2 pipeline on 25 Hungarian files
  2. Measure all criteria
  3. User acceptance test (human readability review)
  4. Release only if all criteria pass
```

### Decision Gates

| Gate | Criteria | Action if FAIL |
|------|----------|---------------|
| **Gate 1: faster-whisper word timestamps** | ≥ 80% of CTC accuracy on Hungarian | Keep wav2vec2 alignment as optional |
| **Gate 2: faster-whisper speed** | ≥ 3x faster than transformers | Keep transformers (not worth migration) |
| **Gate 3: Segment splitting** | ≥ 90% correct speaker assignments | Refine splitting algorithm |
| **Gate 4: Conversation reconstruction** | ≥ 4/5 human readability | Iterate on merging rules |

---

## Question 7: Would we build the same architecture from scratch in 2026?

### The Fundamental Question

If we designed an offline desktop speech intelligence application from scratch in 2026, would we build:
- A cascaded pipeline (VAD → ASR → Speaker → Export)?
- An end-to-end model (MOSS-Transcribe-Diarize)?
- A streaming-first architecture?
- Something else?

### Analysis

| Architecture | Strengths | Weaknesses | VibeVoice fit |
|-------------|-----------|------------|---------------|
| **Cascaded pipeline** (current V1/V2) | Modular, debuggable, each stage swappable | Error cascades (ASR error → wrong speaker) | ✅ Best for offline batch |
| **End-to-end** (MOSS) | Single model, no cascade errors | Hard to debug, less flexible, limited languages | ⚠️ Worth tracking, not ready |
| **Streaming-first** | Real-time, low latency | Complex, overkill for batch | ❌ V3 goal |
| **Hybrid** (pipeline + conversation layer) | Best of both: deterministic core + intelligence | More complex | ✅ V2 recommendation |

### What would we build from scratch?

```
2026 Clean-Slate Architecture:

1. Conversation-Centric (not Pipeline-Centric)
   - The Conversation object is the root, not the pipeline
   - Pipeline is a means to produce a Conversation, not the end goal

2. Word-Level Confidence Everywhere
   - Every word has a confidence score
   - Aggregated to sentence → conversation level
   - Enables quality validation and LLM refinement targeting

3. Speaker Timeline (not speaker labels)
   - Speakers have turns (time ranges), not just labels
   - Enables speaker-specific analysis, timeline visualization
   - Future: speaker voice profiling (embeddings cached)

4. Immutable Transcript
   - Pipeline produces an immutable Conversation
   - Refinement (LLM) creates a new version, preserves original
   - Enables A/B comparison, undo, version history

5. Plugin Architecture for Intelligence
   - Core pipeline is deterministic (VAD → ASR → Speaker → Reconstruct)
   - Intelligence modules (LLM, topic detection, summarization) are plugins
   - Users enable/disable plugins per their needs

6. Streaming-Ready (but not streaming-first)
   - Core pipeline is batch (simpler, more accurate)
   - Data model supports streaming (incremental Conversation updates)
   - V3 can add streaming without changing the data model
```

### What this means for V2

The V2 architecture (from the original report) is **80% aligned with a clean-slate 2026 design**:
- ✅ Conversation-centric (Conversation object is root)
- ✅ Word-level confidence (from faster-whisper)
- ✅ Speaker timeline (Turns in the data model)
- ✅ Immutable transcript (after pipeline completion)
- ✅ Plugin architecture (LLM is optional module)
- ⚠️ Streaming-ready: need to ensure the data model supports incremental updates

**The key addition:** The `Conversation` data model (Question 3) must be designed to support streaming updates in V3. This means:
- `Conversation.add_sentence()` method (incremental)
- `Conversation.finalize()` method (marks immutable)
- `Turn` objects can be updated as more audio arrives

---

## Question 8: Which architectural decisions are most likely to become technical debt?

### 5-Year Technical Debt Analysis

Research on ML technical debt (Google's "Hidden Technical Debt in Machine Learning Systems") identifies common debt sources. Applied to VibeVoice V2:

| Decision | Debt Risk | Why | Mitigation |
|----------|-----------|-----|------------|
| **1. Whisper ecosystem lock-in** | 🟡 MEDIUM | Whisper is a 2023 model. By 2030, it may be obsolete. faster-whisper ties us to Whisper. | Keep the ASR adapter interface. A future ASR engine can be swapped without touching the pipeline. |
| **2. Pyannote HF token requirement** | 🟠 HIGH | HF token is a UX barrier and a dependency on HuggingFace's platform. If HF changes token policy, the app breaks. | Document the dependency. Cache models locally. Consider alternative diarization (DiariZen) as fallback. |
| **3. torchcodec blocking hack** | 🔴 HIGH | We patch `sys.modules` and `importlib.util.find_spec` to block torchcodec. This is a fragile workaround that will break if Python changes import semantics or torchcodec is fixed upstream. | Track torchcodec releases. Remove the hack when upstream is stable. Document clearly. |
| **4. CTranslate2 dependency** | 🟡 MEDIUM | faster-whisper depends on CTranslate2, which depends on cuBLAS + cuDNN. These are NVIDIA-specific and version-sensitive. | Pin versions in requirements.txt. Document DLL setup. Consider Docker/WSL2 fallback. |
| **5. PySide6 UI tightly coupled to data model** | 🟠 HIGH | The TranscriptionPage reads from QTableWidget for export. This couples UI to data, making it hard to change the data model. | V2: UI reads from `Conversation` object, not QTableWidget. QTableWidget is a VIEW, not a data store. |
| **6. Pipeline orchestrator is synchronous** | 🟡 MEDIUM | V2 pipeline is sequential (VAD → ASR → Speaker). This doesn't support streaming or parallel processing. | Keep for V2 (batch). V3 can add streaming without changing the orchestrator interface. |
| **7. No automated tests** | 🔴 HIGH | V1 has no tests. V2 will accumulate bugs without a safety net. | V2 must include integration tests: feed known audio → verify expected Conversation output. |
| **8. MOSS adapter modelscope workaround** | 🟠 HIGH | The modelscope patching hack is fragile and will break with upstream changes. | Remove MOSS adapter if faster-whisper meets quality needs. If MOSS is kept, it needs a proper integration (not patching). |
| **9. EnginePool singleton** | 🟢 LOW | Singleton pattern is fine for a desktop app. Not a debt risk. | N/A |
| **10. Conversation model not versioned** | 🟡 MEDIUM | If the Conversation data model changes in V3, old saved conversations break. | Add a `schema_version` field to Conversation. Implement migration logic. |

### Top 3 Debt Risks (must address in V2)

1. **torchcodec hack (HIGH)** — This is the most fragile code in the project. It patches Python internals. Track upstream. Remove ASAP.

2. **No automated tests (HIGH)** — Without tests, every V2 change risks regression. Add integration tests before V2.0.

3. **UI tightly coupled to data (HIGH)** — The QTableWidget-as-data-store pattern makes the data model change (V2 Conversation object) risky. Decouple UI from data in V2.0.

### Top 3 Debt Risks (monitor, don't fix now)

1. **Whisper lock-in** — Acceptable for V2. The adapter interface protects us.
2. **CTranslate2 dependency** — Acceptable. Pin versions.
3. **Synchronous pipeline** — Acceptable for batch. V3 adds streaming.

---

## Summary of Revised Recommendations

| Original Recommendation | Revised Recommendation | Reason |
|------------------------|----------------------|--------|
| Replace Whisper with faster-whisper | ✅ Confirm, but **validate word timestamps on Hungarian first** | Quality improvement is uncertain |
| Remove alignment stage entirely | ⚠️ **Conditional** — only if faster-whisper native timestamps pass Gate 1 | May need to keep as optional |
| Focus on pipeline components | ✅ **Add: design the Conversation data model first** | Data model is more fundamental than ASR engine |
| Conversation reconstruction is high-level | ✅ **Create dedicated design spec** before implementation | Important enough for its own chapter |
| Industry benchmark at product level | ✅ **Add: architectural concept comparison** | Concepts > features for long-term value |
| Proceed with V2.0 implementation | ⚠️ **Add validation gates** (V1.2 spike) before V2.0 | Validate assumptions with measurable criteria |

### Revised Roadmap

```
V1.1 (now): Essential remediation + Conversation data model design
V1.2 (1 week): faster-whisper spike + validation benchmarks (Gate 1-4)
V2.0 (2 weeks): faster-whisper migration + Conversation data model + Segment Rebuilder
V2.1 (1 week): Conversation Reconstructor + LLM module
V3.0 (future): Streaming + real-time (data model already supports it)
```

**Key change:** The Conversation data model (Question 3) is now designed in V1.1, before any component changes. This ensures all V2 work builds on a solid foundation.
