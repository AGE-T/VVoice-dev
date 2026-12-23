# Minimal Conversation Container — Design Decision

> **Question:** Should we keep a minimal `Conversation` container that owns segments + metadata, without Speaker/Turn/Sentence classes?

---

## Analysis

### Current State (V1)

```python
@dataclass
class Transcript:
    segments: list[TranscriptSegment]
    full_text: str
    language: Optional[str]
    duration_seconds: float
    processing_seconds: float
    created_at: str
    engine_name: str
    source_file: str
    stage_timings: dict
```

**Problem:** `Transcript` mixes content (segments, full_text) with processing metadata (stage_timings, processing_seconds, engine_name). Everything is flat. There's no clean separation between "what the user cares about" and "how it was produced."

### The Minimal Conversation Proposal

```python
@dataclass
class ConversationMetadata:
    """How this conversation was produced. Not user-facing content."""
    source_file: str = ""
    duration_seconds: float = 0.0
    processing_seconds: float = 0.0
    created_at: str = ""
    engine_name: str = ""
    language: Optional[str] = None
    stage_timings: dict = field(default_factory=dict)


@dataclass
class Conversation:
    """The complete speech-to-text result.
    
    This is the single source of truth. The pipeline produces it,
    the UI displays it, and export serializes it.
    """
    segments: list[TranscriptSegment] = field(default_factory=list)
    full_text: str = ""
    metadata: ConversationMetadata = field(default_factory=ConversationMetadata)
    
    # Derived properties (read-only)
    @property
    def char_count(self) -> int:
        return len(self.full_text)
    
    @property
    def word_count(self) -> int:
        return len(self.full_text.split())
    
    @property
    def segment_count(self) -> int:
        return len(self.segments)
    
    @property
    def speakers(self) -> list[str]:
        """Unique speaker labels, sorted by first appearance."""
        seen = []
        for seg in self.segments:
            if seg.speaker and seg.speaker not in seen:
                seen.append(seg.speaker)
        return seen
    
    @property
    def full_text_with_speakers(self) -> str:
        """Text with [Speaker N] labels, one line per speaker change."""
        lines = []
        for seg in self.segments:
            if seg.text:
                if seg.speaker:
                    lines.append(f"[{seg.speaker}] {seg.text}")
                else:
                    lines.append(seg.text)
        return "\n".join(lines)
```

### What This Gives Us

| Benefit | Value |
|---------|-------|
| **Clean root object** | `Conversation` is the single thing the UI, export, and history reference |
| **Content/metadata separation** | `segments` + `full_text` (content) vs `metadata` (how it was made) |
| **Derived properties** | `speakers`, `full_text_with_speakers` computed on-demand, no stale caches |
| **Future-proof** | Adding `summary: str` or `topics: list[str]` later doesn't break anything |
| **Clear semantics** | "Conversation" is what the user has; "Transcript" is just text |

### What This Does NOT Add

| Complexity | Status |
|-----------|--------|
| `Speaker` class | ❌ Not added — `seg.speaker` is a string |
| `Turn` class | ❌ Not added — Pyannote output is consumed internally |
| `Sentence` class | ❌ Not added — `TranscriptSegment` IS a sentence |
| Hierarchical navigation | ❌ Not added — flat list of segments |
| Versioning/immutability | ❌ Not added — just a dataclass |
| Plugin system | ❌ Not added — just a container |

### Cost

| Metric | Value |
|--------|-------|
| New classes | 2 (`Conversation`, `ConversationMetadata`) |
| New lines | ~35 |
| Complexity added | Minimal — one extra nesting level |
| Migration effort | Rename `Transcript` → `Conversation`, move 6 fields into `metadata` |

---

## Comparison: Three Options

### Option A: Keep `Transcript` as-is (V1 current)

```python
Transcript(segments, full_text, language, duration_seconds, processing_seconds, 
           created_at, engine_name, source_file, stage_timings)
```

- **Pro:** Zero migration effort
- **Con:** Mixed concerns, no clean root, no `full_text_with_speakers`

### Option B: Minimal `Conversation` (proposed)

```python
Conversation(
    segments, 
    full_text, 
    metadata=ConversationMetadata(source_file, duration_seconds, ...)
)
```

- **Pro:** Clean separation, derived properties, future-proof, 35 lines
- **Con:** Small migration effort (rename + restructure)

### Option C: Full Conversation hierarchy (original V2 proposal)

```python
Conversation(speakers, turns, sentences, metadata)
  → Speaker(id, label, embedding, total_speaking_time)
  → Turn(speaker_id, start, end, confidence)
  → Sentence(id, speaker_id, text, words, confidence)
    → Word(text, start, end, confidence)
```

- **Pro:** Full object graph, maximum expressiveness
- **Con:** 5 classes, ~150 lines, high complexity, over-engineered for one developer

---

## Recommendation: Option B (Minimal Conversation)

**Yes, keep a minimal Conversation container.** Here's why:

1. **It costs almost nothing.** 35 lines, 2 dataclasses. Less code than the current `Transcript`.

2. **It solves a real problem.** The current `Transcript` mixes content with metadata. When the UI wants to display text, it shouldn't need to know about `stage_timings`. When export wants to serialize, it can choose to include or exclude metadata.

3. **It's the right level of abstraction.** The user has a "conversation" — that's the mental model. The pipeline produces a conversation. The UI displays a conversation. The export formats a conversation. Having `Conversation` as the root makes the code read naturally:
   ```python
   conversation = pipeline.process_file(audio, ...)
   ui.display(conversation)
   exporter.export(conversation, "json")
   history.add(conversation)
   ```

4. **It's future-proof without being over-built.** If you later want to add:
   - `conversation.summary = llm.summarize(conversation)` — one field, no refactor
   - `conversation.topics = topic_detector.extract(conversation)` — one field, no refactor
   - `conversation.confidence = avg(seg.confidence for seg in segments)` — one property, no refactor

   None of these require restructuring the class hierarchy.

5. **The `speakers` derived property is genuinely useful.** Instead of scanning segments every time you need the speaker list, it's a property. This is used by the UI (speaker selector), export (speaker list), and stats.

6. **The `full_text_with_speakers` property is genuinely useful.** This was P1-5 in the remediation plan. Having it as a derived property on `Conversation` is cleaner than a standalone function.

---

## Implementation

### types.py changes

```python
@dataclass
class ConversationMetadata:
    """Processing metadata. Not user-facing content."""
    source_file: str = ""
    duration_seconds: float = 0.0
    processing_seconds: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    engine_name: str = ""
    language: Optional[str] = None
    stage_timings: dict = field(default_factory=dict)


@dataclass
class Conversation:
    """The complete speech-to-text result.
    
    Single source of truth: pipeline produces it, UI displays it,
    export serializes it, history stores it.
    """
    segments: list[TranscriptSegment] = field(default_factory=list)
    full_text: str = ""
    metadata: ConversationMetadata = field(default_factory=ConversationMetadata)
    
    @property
    def char_count(self) -> int:
        return len(self.full_text)
    
    @property
    def word_count(self) -> int:
        return len(self.full_text.split())
    
    @property
    def segment_count(self) -> int:
        return len(self.segments)
    
    @property
    def speakers(self) -> list[str]:
        """Unique speaker labels, sorted by first appearance."""
        seen = []
        for seg in self.segments:
            if seg.speaker and seg.speaker not in seen:
                seen.append(seg.speaker)
        return seen
    
    @property
    def full_text_with_speakers(self) -> str:
        """Text with [Speaker N] labels."""
        lines = []
        for seg in self.segments:
            if seg.text:
                if seg.speaker:
                    lines.append(f"[{seg.speaker}] {seg.text}")
                else:
                    lines.append(seg.text)
        return "\n".join(lines)


# Keep TranscriptSegment as-is (just add words/confidence):
@dataclass
class TranscriptSegment:
    text: str
    start: float = 0.0
    end: float = 0.0
    speaker: Optional[str] = None
    words: list[dict] = field(default_factory=list)
    language: Optional[str] = None
    confidence: Optional[float] = None  # NEW
```

### Pipeline changes (pipeline.py)

```python
# Before:
transcript = Transcript(
    segments=segments,
    full_text=full_text,
    language=options.language,
    duration_seconds=len(audio) / sample_rate,
    ...
)

# After:
conversation = Conversation(
    segments=segments,
    full_text=full_text,
    metadata=ConversationMetadata(
        source_file=source_file,
        duration_seconds=len(audio) / sample_rate,
        processing_seconds=round(time.time() - start_time, 2),
        engine_name=self.asr.info.name,
        language=options.language if options.language != "auto" else None,
        stage_timings=stage_timings,
    ),
)
```

### Worker changes (pipeline_worker.py)

```python
# Before:
self.file_done.emit(filename, transcript.full_text, seg_list, stats)

# After:
self.file_done.emit(filename, conversation.full_text, seg_list, stats)
# (No change — the signal still passes the same data)
```

### UI changes (transcription_page.py)

Minimal — the UI already works with dicts, not the `Transcript` object directly. The `Conversation` object is only used at the pipeline level.

### Export changes (export_engine.py)

```python
# Optional: add a Conversation-level export method
def export_conversation(self, conversation: Conversation, fmt: str) -> str:
    if fmt == "json":
        return json.dumps({
            "text": conversation.full_text,
            "text_with_speakers": conversation.full_text_with_speakers,
            "speakers": conversation.speakers,
            "segments": [...],
            "metadata": {...},
        }, indent=2)
```

---

## Migration Strategy

1. **V1.1:** Add `Conversation` + `ConversationMetadata` to `types.py`. Keep `Transcript` as an alias for backward compatibility.
2. **V1.2:** Pipeline produces `Conversation` instead of `Transcript`.
3. **V2.0:** Remove `Transcript` alias. `Conversation` is the only type.

**Migration risk:** Very low. The pipeline is the only producer of `Transcript`. The UI receives dicts (not the object). Export receives `TranscriptSegment` list (not the container).

---

## Conclusion

**Yes, keep a minimal `Conversation` container.** It is the right level of abstraction:

- **Not too little** (Option A — flat Transcript with mixed concerns)
- **Just right** (Option B — Conversation owns segments + metadata, derived properties)
- **Not too much** (Option C — 5-class hierarchy with Speaker/Turn/Sentence/Word)

The minimal `Conversation` gives us:
- A clean root object (`conversation = pipeline.process(...)`)
- Content/metadata separation (`conversation.segments` vs `conversation.metadata`)
- Useful derived properties (`speakers`, `full_text_with_speakers`)
- Future extensibility (add fields without refactoring)
- 35 lines of code, 2 dataclasses

This is not over-engineering. This is the minimum viable abstraction.
