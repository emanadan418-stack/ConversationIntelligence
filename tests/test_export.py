"""Tests for export formats: Markdown, JSON, plain text, CSV."""
import json
import pytest
from src.export import to_csv_action_items, to_json, to_markdown, to_plain_text
from src.schemas import MeetingJob, ProcessingStatus


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def test_markdown_contains_summary(sample_analysis, sample_transcript):
    job = MeetingJob(title="Test Meeting")
    job.status = ProcessingStatus.COMPLETE
    md = to_markdown(job, sample_transcript, sample_analysis)
    assert "# Test Meeting" in md
    assert sample_analysis.executive_summary in md
    assert "Action Items" in md
    assert "Decisions" in md


def test_markdown_includes_disclaimer(sample_analysis, sample_transcript):
    job = MeetingJob(title="T")
    md = to_markdown(job, sample_transcript, sample_analysis)
    assert "AI-generated" in md or "human review" in md


def test_markdown_evidence_section(sample_analysis, sample_transcript):
    job = MeetingJob(title="T")
    md = to_markdown(job, sample_transcript, sample_analysis)
    assert "Evidence" in md


def test_markdown_no_analysis(sample_transcript):
    job = MeetingJob(title="T")
    md = to_markdown(job, sample_transcript, None)
    # Should not crash; transcript section present
    assert "Transcript" in md or len(md) > 10


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def test_json_is_valid(sample_analysis, sample_transcript):
    job = MeetingJob(title="T")
    js = to_json(job, sample_transcript, sample_analysis)
    data = json.loads(js)
    assert "meeting_id" in data
    assert "disclaimer" in data
    assert "analysis" in data


def test_json_contains_action_items(sample_analysis, sample_transcript):
    job = MeetingJob(title="T")
    js = to_json(job, sample_transcript, sample_analysis)
    data = json.loads(js)
    assert data["analysis"]["action_items"][0]["owner"] == "Speaker 2"


# ---------------------------------------------------------------------------
# Plain text transcript
# ---------------------------------------------------------------------------

def test_plain_text_transcript(sample_transcript):
    job = MeetingJob(title="My Meeting")
    txt = to_plain_text(sample_transcript, job)
    assert "My Meeting" in txt
    assert "Speaker 1" in txt or "Speaker 2" in txt


def test_plain_text_has_timestamps(sample_transcript):
    txt = to_plain_text(sample_transcript)
    # Should have time markers like [00:00]
    assert "[" in txt and "]" in txt


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def test_csv_action_items(sample_analysis):
    csv = to_csv_action_items(sample_analysis)
    assert "Description" in csv  # header
    assert "Speaker 2" in csv
    assert "Friday" in csv


def test_csv_empty_analysis():
    from src.schemas import MeetingAnalysis
    analysis = MeetingAnalysis(meeting_id="m1", executive_summary="x", action_items=[])
    csv = to_csv_action_items(analysis)
    lines = [l for l in csv.strip().split("\n") if l]
    assert len(lines) == 1  # only header
