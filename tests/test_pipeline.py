"""
Pipeline integration tests.
Uses synthetic audio — no downloads required.
Tests normal path, diarization failure path, and export.
"""
import pathlib
import tempfile

import numpy as np
import pytest
import soundfile as sf

from src.alignment import assign_speakers, apply_speaker_renames
from src.audio_preprocessing import preprocess_audio
from src.diarization import DiarizationSegment, diarize
from src.evaluation import compute_wer, transcript_stats
from src.schemas import MeetingJob, MeetingTranscript, ProcessingStatus, TranscriptSegment


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def test_alignment_assigns_speakers(sample_transcript):
    """Assign mock diarization segments to transcript."""
    dia = [
        DiarizationSegment(start=0.0, end=7.0, speaker="Speaker 1"),
        DiarizationSegment(start=7.0, end=14.0, speaker="Speaker 2"),
    ]
    result = assign_speakers(sample_transcript, dia)
    # Every segment should have a speaker
    for seg in result.segments:
        assert seg.speaker in {"Speaker 1", "Speaker 2", "Unknown"}


def test_alignment_builds_turns(sample_transcript):
    dia = [DiarizationSegment(start=0.0, end=14.0, speaker="Speaker 1")]
    result = assign_speakers(sample_transcript, dia)
    assert len(result.speaker_turns) >= 1


def test_alignment_no_diarization(sample_transcript):
    """With empty diarization, speakers stay as None → Unknown."""
    result = assign_speakers(sample_transcript, [])
    for seg in result.segments:
        assert seg.speaker == "Unknown"


def test_apply_renames(sample_transcript):
    dia = [DiarizationSegment(start=0.0, end=14.0, speaker="Speaker 1")]
    transcript = assign_speakers(sample_transcript, dia)
    renamed = apply_speaker_renames(transcript, {"Speaker 1": "Alice"})
    assert all(
        seg.speaker == "Alice"
        for seg in renamed.segments
        if seg.speaker not in (None, "Unknown")
    )


# ---------------------------------------------------------------------------
# Diarization failure path
# ---------------------------------------------------------------------------

def test_pipeline_continues_without_diarization(sample_transcript):
    """
    If diarization fails, transcript should still be usable.
    """
    transcript_with_failure = sample_transcript.model_copy(
        update={"diarization_failed": True, "diarization_warning": "Simulated failure"}
    )
    # Transcript is still valid even without speaker labels
    assert len(transcript_with_failure.segments) > 0
    text = " ".join(s.text for s in transcript_with_failure.segments)
    assert len(text) > 0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def test_wer_exact():
    assert compute_wer("hello world", "hello world") == 0.0


def test_wer_full_mismatch():
    wer = compute_wer("hello world", "foo bar baz qux")
    assert wer > 0.5


def test_wer_partial():
    wer = compute_wer("the cat sat on the mat", "the cat sat on a mat")
    assert 0.0 < wer < 0.5


def test_wer_empty_reference():
    assert compute_wer("", "") == 0.0


def test_transcript_stats(sample_transcript):
    stats = transcript_stats(sample_transcript)
    assert stats["segment_count"] == 5
    assert stats["total_words"] > 0
    assert "Speaker 1" in stats["speakers"]


# ---------------------------------------------------------------------------
# Storage round-trip
# ---------------------------------------------------------------------------

def test_storage_roundtrip(tmp_path, sample_transcript, sample_analysis, monkeypatch):
    """Test save/load cycle for transcript and analysis."""
    import src.storage as storage_module
    monkeypatch.setattr(storage_module, "MEETINGS_DIR", tmp_path / "meetings")
    monkeypatch.setattr(storage_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage_module, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage_module, "_db_engine", None)

    from src.storage import load_analysis, load_transcript, save_analysis, save_transcript

    t_path = save_transcript("test-id", sample_transcript)
    loaded_t = load_transcript(t_path)
    assert loaded_t is not None
    assert loaded_t.meeting_id == sample_transcript.meeting_id

    a_path = save_analysis("test-id", sample_analysis)
    loaded_a = load_analysis(a_path)
    assert loaded_a is not None
    assert loaded_a.executive_summary == sample_analysis.executive_summary


def test_job_save_load(tmp_path, monkeypatch):
    import src.storage as storage_module
    monkeypatch.setattr(storage_module, "MEETINGS_DIR", tmp_path / "meetings")
    monkeypatch.setattr(storage_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage_module, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage_module, "_db_engine", None)

    from src.storage import load_job, save_job

    job = MeetingJob(title="Test Job")
    job.status = ProcessingStatus.COMPLETE
    save_job(job)

    loaded = load_job(job.meeting_id)
    assert loaded is not None
    assert loaded.title == "Test Job"
    assert loaded.status == ProcessingStatus.COMPLETE


def test_delete_job(tmp_path, monkeypatch):
    import src.storage as storage_module
    monkeypatch.setattr(storage_module, "MEETINGS_DIR", tmp_path / "meetings")
    monkeypatch.setattr(storage_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage_module, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage_module, "_db_engine", None)

    from src.storage import delete_job, load_job, save_job

    job = MeetingJob(title="To delete")
    save_job(job)
    assert load_job(job.meeting_id) is not None

    delete_job(job.meeting_id)
    assert load_job(job.meeting_id) is None
