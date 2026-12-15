"""Shared pytest fixtures."""
from __future__ import annotations

import pathlib
import tempfile
import uuid

import numpy as np
import pytest
import soundfile as sf

from src.schemas import (
    ActionItem,
    Decision,
    EvidenceReference,
    MeetingAnalysis,
    MeetingTranscript,
    TranscriptSegment,
)


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def _make_audio(duration=3.0, sr=16000, freq=440.0) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Two alternating "voices" for basic diarization testing
    signal = np.zeros_like(t)
    half = len(t) // 2
    signal[:half] = 0.4 * np.sin(2 * np.pi * freq * t[:half])
    signal[half:] = 0.4 * np.sin(2 * np.pi * (freq * 1.5) * t[half:])
    return signal.astype(np.float32)


@pytest.fixture
def sample_wav(tmp_path):
    """A short WAV file for testing."""
    audio = _make_audio(duration=3.0)
    path = tmp_path / "sample.wav"
    sf.write(str(path), audio, 16000, subtype="PCM_16")
    return str(path)


@pytest.fixture
def long_wav(tmp_path):
    """A longer WAV file for chunk testing."""
    audio = _make_audio(duration=10.0)
    path = tmp_path / "long.wav"
    sf.write(str(path), audio, 16000, subtype="PCM_16")
    return str(path)


@pytest.fixture
def empty_wav(tmp_path):
    """An empty WAV file (should fail validation)."""
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    return str(path)


# ---------------------------------------------------------------------------
# Schema fixtures
# ---------------------------------------------------------------------------

def _make_segment(text="Hello world", start=0.0, end=2.0, speaker="Speaker 1") -> TranscriptSegment:
    return TranscriptSegment(
        segment_id=str(uuid.uuid4()),
        start=start,
        end=end,
        text=text,
        speaker=speaker,
    )


@pytest.fixture
def sample_transcript():
    segments = [
        _make_segment("Let us start the meeting.", 0.0, 2.0, "Speaker 1"),
        _make_segment("Sure, what is on the agenda?", 2.5, 5.0, "Speaker 2"),
        _make_segment("We need to finish the report by Friday.", 5.5, 8.0, "Speaker 1"),
        _make_segment("I will take care of that.", 8.5, 10.0, "Speaker 2"),
        _make_segment("Any concerns about the timeline?", 10.5, 13.0, "Speaker 1"),
    ]
    return MeetingTranscript(
        meeting_id="test-meeting-001",
        segments=segments,
        stt_model="base",
        speakers=["Speaker 1", "Speaker 2"],
    )


@pytest.fixture
def sample_analysis(sample_transcript):
    seg = sample_transcript.segments[2]
    evidence = [
        EvidenceReference(
            segment_id=seg.segment_id,
            start=seg.start,
            end=seg.end,
            text=seg.text,
            speaker=seg.speaker,
        )
    ]
    return MeetingAnalysis(
        meeting_id="test-meeting-001",
        executive_summary="A short meeting discussing report deadlines.",
        main_topics=["Report deadline", "Timeline concerns"],
        decisions=[
            Decision(description="Report due Friday", evidence=evidence)
        ],
        action_items=[
            ActionItem(
                description="Finish report by Friday",
                owner="Speaker 2",
                deadline="Friday",
                evidence=evidence,
            )
        ],
        llm_model="llama3.2:3b",
    )
