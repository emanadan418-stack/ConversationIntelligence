"""Tests for evidence validation and cross-linking."""
import pytest
from src.evidence import build_valid_segment_ids, find_segment_by_id, validate_evidence
from src.schemas import (
    ActionItem,
    Decision,
    EvidenceReference,
    MeetingAnalysis,
)


def _fake_evidence(seg):
    return EvidenceReference(
        segment_id=seg.segment_id,
        start=seg.start,
        end=seg.end,
        text=seg.text,
        speaker=seg.speaker,
    )


def test_valid_evidence(sample_transcript, sample_analysis):
    ok, errors = validate_evidence(sample_analysis, sample_transcript)
    assert ok, errors


def test_invalid_segment_id(sample_transcript):
    bad_evidence = EvidenceReference(
        segment_id="nonexistent-id-9999",
        start=0.0,
        end=1.0,
        text="fake",
    )
    analysis = MeetingAnalysis(
        meeting_id="m1",
        executive_summary="test",
        decisions=[Decision(description="d1", evidence=[bad_evidence])],
    )
    ok, errors = validate_evidence(analysis, sample_transcript)
    assert not ok
    assert len(errors) > 0


def test_empty_evidence_always_valid(sample_transcript):
    analysis = MeetingAnalysis(
        meeting_id="m1",
        executive_summary="nothing",
        action_items=[ActionItem(description="do something", evidence=[])],
    )
    ok, errors = validate_evidence(analysis, sample_transcript)
    assert ok
    assert errors == []


def test_build_valid_segment_ids(sample_transcript):
    ids = build_valid_segment_ids(sample_transcript)
    assert len(ids) == len(sample_transcript.segments)
    for seg in sample_transcript.segments:
        assert seg.segment_id in ids


def test_find_segment(sample_transcript):
    target = sample_transcript.segments[1]
    found = find_segment_by_id(sample_transcript, target.segment_id)
    assert found is not None
    assert found.text == target.text


def test_find_segment_missing(sample_transcript):
    result = find_segment_by_id(sample_transcript, "does-not-exist")
    assert result is None


def test_action_item_unassigned_no_evidence():
    """Action items with no evidence and Unassigned owner should still validate."""
    ai = ActionItem(description="Review the docs", owner="Unassigned", evidence=[])
    assert ai.owner == "Unassigned"
    assert ai.deadline == "Not specified"


def test_action_item_no_invented_deadline():
    """Deadline must default to Not specified, not an invented date."""
    ai = ActionItem(description="Fix the bug")
    assert ai.deadline == "Not specified"
