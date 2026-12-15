"""Tests for Pydantic schema validation."""
import pytest
from src.schemas import (
    ActionItem,
    Decision,
    EvidenceReference,
    MeetingAnalysis,
    MeetingJob,
    MeetingTranscript,
    ProcessingStatus,
    TranscriptSegment,
)


def test_transcript_segment_defaults():
    seg = TranscriptSegment(start=0.0, end=1.0, text="Hello")
    assert seg.segment_id  # auto-generated UUID
    assert seg.speaker is None
    assert not seg.is_uncertain


def test_action_item_defaults():
    ai = ActionItem(description="Fix the bug")
    assert ai.owner == "Unassigned"
    assert ai.deadline == "Not specified"
    assert ai.status == "Open"


def test_decision_requires_description():
    d = Decision(description="Ship by Friday")
    assert d.description == "Ship by Friday"
    assert d.evidence == []


def test_meeting_analysis_summary_required():
    a = MeetingAnalysis(
        meeting_id="m1",
        executive_summary="Meeting about Q4 plans",
    )
    assert a.executive_summary == "Meeting about Q4 plans"
    assert a.action_items == []
    assert a.warnings == []


def test_meeting_job_status_enum():
    job = MeetingJob()
    assert job.status == ProcessingStatus.PENDING
    job.status = ProcessingStatus.COMPLETE
    assert job.status == ProcessingStatus.COMPLETE


def test_evidence_reference_fields():
    ev = EvidenceReference(
        segment_id="abc-123",
        start=1.5,
        end=3.0,
        text="We will ship Monday",
        speaker="Speaker 1",
    )
    assert ev.start == 1.5
    assert ev.speaker == "Speaker 1"


def test_transcript_serialisation(sample_transcript):
    json_str = sample_transcript.model_dump_json()
    restored = MeetingTranscript.model_validate_json(json_str)
    assert restored.meeting_id == sample_transcript.meeting_id
    assert len(restored.segments) == len(sample_transcript.segments)


def test_analysis_serialisation(sample_analysis):
    json_str = sample_analysis.model_dump_json()
    restored = MeetingAnalysis.model_validate_json(json_str)
    assert restored.meeting_id == sample_analysis.meeting_id
    assert len(restored.action_items) == 1
    assert restored.action_items[0].owner == "Speaker 2"
