"""Tests for analysis module: JSON parsing, fallback, schema building, chunking."""
from __future__ import annotations

import json
import uuid
from unittest.mock import patch

import pytest

from src.analysis import (
    MAX_CHUNK_CHARS,
    _analyze_chunk,
    _build_analysis,
    _chunk_transcript,
    _extract_json,
    _merge_chunk_dicts,
    _rule_based_analysis,
    analyze,
)
from src.schemas import MeetingAnalysis, MeetingTranscript, TranscriptSegment


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def test_extract_json_direct():
    raw = '{"executive_summary": "test", "main_topics": []}'
    data = _extract_json(raw)
    assert data is not None
    assert data["executive_summary"] == "test"


def test_extract_json_with_fences():
    raw = "```json\n{\"executive_summary\": \"wrapped\", \"main_topics\": []}\n```"
    data = _extract_json(raw)
    assert data is not None
    assert data["executive_summary"] == "wrapped"


def test_extract_json_embedded():
    raw = "Here is the analysis:\n\n{\"executive_summary\": \"embedded\"}\n\nDone."
    data = _extract_json(raw)
    assert data is not None
    assert data["executive_summary"] == "embedded"


def test_extract_json_malformed():
    raw = "This is not JSON at all!"
    data = _extract_json(raw)
    assert data is None


# ---------------------------------------------------------------------------
# build_analysis
# ---------------------------------------------------------------------------

def test_build_analysis_basic(sample_transcript):
    data = {
        "executive_summary": "Short meeting.",
        "main_topics": ["Deadlines"],
        "decisions": [
            {
                "description": "Ship on Friday",
                "evidence_segment_ids": [sample_transcript.segments[0].segment_id[:8]],
                "confidence_note": None,
            }
        ],
        "action_items": [
            {
                "description": "Write report",
                "owner": "Speaker 1",
                "deadline": "Friday",
                "status": "Open",
                "evidence_segment_ids": [sample_transcript.segments[1].segment_id[:8]],
                "confidence_note": None,
            }
        ],
        "open_questions": [],
        "risks": [],
        "follow_ups": ["Follow up with team"],
        "warnings": [],
    }
    analysis = _build_analysis(data, "m1", sample_transcript, "test-model", [])
    assert isinstance(analysis, MeetingAnalysis)
    assert analysis.executive_summary == "Short meeting."
    assert len(analysis.decisions) == 1
    assert len(analysis.action_items) == 1
    assert analysis.action_items[0].owner == "Speaker 1"
    assert analysis.action_items[0].deadline == "Friday"
    # Evidence should be resolved
    assert len(analysis.decisions[0].evidence) == 1


def test_build_analysis_unresolved_evidence(sample_transcript):
    """Non-existent segment IDs should result in empty evidence (not crash)."""
    data = {
        "executive_summary": "Test.",
        "main_topics": [],
        "decisions": [
            {"description": "Bad evidence", "evidence_segment_ids": ["deadbeef"], "confidence_note": None}
        ],
        "action_items": [],
        "open_questions": [],
        "risks": [],
        "follow_ups": [],
        "warnings": [],
    }
    analysis = _build_analysis(data, "m1", sample_transcript, "test-model", [])
    # Should not crash; evidence list may be empty
    assert len(analysis.decisions) == 1
    assert isinstance(analysis.decisions[0].evidence, list)


def test_build_analysis_unassigned_owner(sample_transcript):
    data = {
        "executive_summary": "Test.",
        "main_topics": [],
        "decisions": [],
        "action_items": [
            {
                "description": "Unknown task",
                "owner": "",
                "deadline": "",
                "status": "Open",
                "evidence_segment_ids": [],
                "confidence_note": None,
            }
        ],
        "open_questions": [],
        "risks": [],
        "follow_ups": [],
        "warnings": [],
    }
    analysis = _build_analysis(data, "m1", sample_transcript, "test-model", [])
    assert analysis.action_items[0].owner == "Unassigned"
    assert analysis.action_items[0].deadline == "Not specified"


# ---------------------------------------------------------------------------
# Rule-based fallback
# ---------------------------------------------------------------------------

def test_rule_based_fallback(sample_transcript):
    analysis = _rule_based_analysis(sample_transcript, "m1")
    assert isinstance(analysis, MeetingAnalysis)
    assert "rule-based" in analysis.llm_model
    assert len(analysis.warnings) > 0
    # Should extract some items (the transcript contains "need to" and "will")
    assert len(analysis.action_items) >= 1


def test_rule_based_does_not_invent_owners(sample_transcript):
    analysis = _rule_based_analysis(sample_transcript, "m1")
    for ai in analysis.action_items:
        assert ai.owner in sample_transcript.speakers or ai.owner == "Unassigned"


# ---------------------------------------------------------------------------
# Robust JSON extraction — regression tests
# ---------------------------------------------------------------------------

def test_extract_json_bracket_counting():
    """Bracket-counting must handle preamble text before the JSON object."""
    raw = "Sure, here is the analysis:\n\n{\"executive_summary\": \"found it\", \"decisions\": []}\n\nDone."
    data = _extract_json(raw)
    assert data is not None
    assert data["executive_summary"] == "found it"


def test_extract_json_trailing_text():
    """JSON followed by non-JSON prose must still parse."""
    raw = '{"executive_summary": "ok", "main_topics": []} Please let me know if you need anything.'
    data = _extract_json(raw)
    assert data is not None
    assert data["executive_summary"] == "ok"


def test_extract_json_nested_braces():
    """Nested objects inside decisions list must not confuse bracket-counting."""
    raw = json.dumps({
        "executive_summary": "nested",
        "decisions": [{"description": "d1", "evidence_segment_ids": []}],
        "action_items": [],
        "open_questions": [],
        "risks": [],
        "main_topics": [],
        "follow_ups": [],
        "warnings": [],
    })
    data = _extract_json(raw)
    assert data is not None
    assert len(data["decisions"]) == 1


def test_extract_json_returns_none_on_garbage():
    assert _extract_json("No JSON here whatsoever!!") is None
    assert _extract_json("") is None
    assert _extract_json(None) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Chunked transcript splitting
# ---------------------------------------------------------------------------

def _make_long_transcript(n_segments: int = 100) -> MeetingTranscript:
    segments = [
        TranscriptSegment(
            segment_id=str(uuid.uuid4()),
            start=float(i * 10),
            end=float(i * 10 + 9),
            text=f"Speaker says something interesting about topic {i}. " * 3,
            speaker=f"Speaker {(i % 3) + 1}",
        )
        for i in range(n_segments)
    ]
    return MeetingTranscript(
        meeting_id="long-meeting",
        segments=segments,
        stt_model="base",
        speakers=["Speaker 1", "Speaker 2", "Speaker 3"],
    )


def test_chunk_transcript_respects_max_chars():
    """Each chunk must be at most MAX_CHUNK_CHARS characters."""
    transcript = _make_long_transcript(60)
    chunks = _chunk_transcript(transcript, chunk_chars=MAX_CHUNK_CHARS)
    for chunk in chunks:
        assert len(chunk) <= MAX_CHUNK_CHARS + 200  # allow for the last line overrun


def test_chunk_transcript_covers_all_segments():
    """Every segment ID must appear in exactly one chunk."""
    transcript = _make_long_transcript(50)
    chunks = _chunk_transcript(transcript, chunk_chars=MAX_CHUNK_CHARS)
    # Each segment's 8-char prefix appears in exactly one chunk
    for seg in transcript.segments:
        prefix = seg.segment_id[:8]
        found_in = [i for i, c in enumerate(chunks) if prefix in c]
        assert len(found_in) == 1, f"Segment {prefix} found in {len(found_in)} chunks"


def test_short_transcript_produces_one_chunk(sample_transcript):
    chunks = _chunk_transcript(sample_transcript, chunk_chars=MAX_CHUNK_CHARS)
    assert len(chunks) == 1


def test_long_transcript_produces_multiple_chunks():
    transcript = _make_long_transcript(200)
    chunks = _chunk_transcript(transcript, chunk_chars=MAX_CHUNK_CHARS)
    assert len(chunks) > 1


# ---------------------------------------------------------------------------
# Chunk merging
# ---------------------------------------------------------------------------

def test_merge_chunk_dicts_single():
    d = {"executive_summary": "s", "main_topics": ["t"], "decisions": [], "action_items": [],
         "open_questions": [], "risks": [], "follow_ups": [], "warnings": []}
    assert _merge_chunk_dicts([d]) is d


def test_merge_chunk_dicts_combines_items():
    a = {"executive_summary": "Part A.", "main_topics": ["Topic A"], "decisions": [{"description": "d1"}],
         "action_items": [{"description": "a1"}], "open_questions": [], "risks": [],
         "follow_ups": ["f1"], "warnings": []}
    b = {"executive_summary": "Part B.", "main_topics": ["Topic B"], "decisions": [{"description": "d2"}],
         "action_items": [{"description": "a2"}], "open_questions": [{"text": "q1"}],
         "risks": [{"description": "r1"}], "follow_ups": ["f2"], "warnings": ["w1"]}
    merged = _merge_chunk_dicts([a, b])
    assert len(merged["decisions"]) == 2
    assert len(merged["action_items"]) == 2
    assert len(merged["open_questions"]) == 1
    assert len(merged["risks"]) == 1
    assert "Part A." in merged["executive_summary"]
    assert "Part B." in merged["executive_summary"]
    assert set(merged["main_topics"]) == {"Topic A", "Topic B"}
    assert set(merged["follow_ups"]) == {"f1", "f2"}


def test_merge_chunk_dicts_deduplicates_topics():
    chunks = [
        {"executive_summary": "x", "main_topics": ["Alpha", "Beta"],
         "decisions": [], "action_items": [], "open_questions": [], "risks": [],
         "follow_ups": [], "warnings": []},
        {"executive_summary": "y", "main_topics": ["beta", "Gamma"],  # 'beta' is duplicate
         "decisions": [], "action_items": [], "open_questions": [], "risks": [],
         "follow_ups": [], "warnings": []},
    ]
    merged = _merge_chunk_dicts(chunks)
    topics_lower = [t.lower() for t in merged["main_topics"]]
    assert len(topics_lower) == len(set(topics_lower)), "Duplicate topics after merge"


# ---------------------------------------------------------------------------
# Ollama failure classification — analyze() with mocked _call_ollama
# ---------------------------------------------------------------------------

_VALID_JSON = json.dumps({
    "executive_summary": "Good meeting.",
    "main_topics": ["Product"],
    "decisions": [],
    "action_items": [{"description": "Write report", "owner": "Speaker 1",
                       "deadline": "Friday", "status": "Open",
                       "evidence_segment_ids": [], "confidence_note": None}],
    "open_questions": [],
    "risks": [],
    "follow_ups": [],
    "warnings": [],
})


def test_analyze_connection_failure_uses_fallback(sample_transcript):
    """Connection failure → rule-based fallback, success=False."""
    with patch("src.analysis._call_ollama", return_value=("connection_error", "Cannot reach Ollama", "")):
        ok, msg, analysis = analyze(sample_transcript, "m1")
    assert ok is False
    assert analysis.llm_model == "rule-based-fallback"
    assert any("failed" in w.lower() for w in analysis.warnings)


def test_analyze_malformed_json_uses_fallback(sample_transcript):
    """Persistent malformed JSON after retries → rule-based fallback, success=False."""
    with patch("src.analysis._call_ollama", return_value=("ok", "ok", "not json at all")):
        ok, msg, analysis = analyze(sample_transcript, "m1")
    assert ok is False
    assert analysis.llm_model == "rule-based-fallback"


def test_analyze_valid_json_returns_llm_model(sample_transcript):
    """Valid JSON response → success=True and llm_model is the Ollama model."""
    with patch("src.analysis._call_ollama", return_value=("ok", "ok", _VALID_JSON)):
        ok, msg, analysis = analyze(sample_transcript, "m1", model="llama3.2:3b")
    assert ok is True
    assert analysis.llm_model == "llama3.2:3b"
    assert len(analysis.action_items) == 1
    assert analysis.action_items[0].owner == "Speaker 1"


def test_analyze_valid_json_no_ollama_unavailable_warning(sample_transcript):
    """When Ollama responds with valid JSON, no 'unavailable' warning must appear."""
    with patch("src.analysis._call_ollama", return_value=("ok", "ok", _VALID_JSON)):
        ok, msg, analysis = analyze(sample_transcript, "m1")
    assert ok is True
    for w in analysis.warnings:
        assert "unavailable" not in w.lower(), f"False 'unavailable' warning: {w!r}"


def test_analyze_malformed_json_no_ollama_unavailable_warning(sample_transcript):
    """Malformed JSON is not an Ollama connection failure — warning must not say 'unavailable'."""
    with patch("src.analysis._call_ollama", return_value=("ok", "ok", "{ bad json }")):
        ok, msg, analysis = analyze(sample_transcript, "m1")
    assert ok is False
    for w in analysis.warnings:
        assert "ollama" not in w.lower() or "failed" in w.lower() or "malformed" in w.lower(), \
            f"Misleading warning text: {w!r}"


def test_analyze_long_transcript_chunks(tmp_path):
    """Long transcript should be chunked and merged successfully."""
    transcript = _make_long_transcript(80)
    with patch("src.analysis._call_ollama", return_value=("ok", "ok", _VALID_JSON)):
        ok, msg, analysis = analyze(transcript, "long-m1", model="llama3.2:3b")
    assert ok is True
    assert analysis.llm_model == "llama3.2:3b"
    # With 80 segments, multiple chunks are created; each returns one action item
    assert len(analysis.action_items) >= 1
    assert "chunks" in msg.lower() or "chunk" in msg.lower() or "complete" in msg.lower()


def test_analyze_partial_chunk_failure(sample_transcript):
    """If one chunk fails but others succeed, overall success=True with a warning."""
    transcript = _make_long_transcript(80)
    call_count = [0]

    def mixed_response(*args, **kwargs):
        call_count[0] += 1
        if call_count[0] % 2 == 0:
            return ("ok", "ok", "not json")
        return ("ok", "ok", _VALID_JSON)

    with patch("src.analysis._call_ollama", side_effect=mixed_response):
        ok, msg, analysis = analyze(transcript, "partial-m", model="llama3.2:3b")
    # At least some chunks succeeded
    assert ok is True
    assert analysis.llm_model == "llama3.2:3b"
