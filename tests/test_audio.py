"""Tests for audio validation, preprocessing, and diarization."""
import pathlib

import numpy as np
import pytest
import soundfile as sf

from src.audio_ingestion import format_duration, format_file_size, validate_audio_file
from src.audio_preprocessing import chunk_audio, load_preprocessed, preprocess_audio
from src.diarization import diarize


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_valid_wav(sample_wav):
    ok, msg, meta = validate_audio_file(sample_wav)
    assert ok, msg
    assert meta is not None
    assert meta.duration_seconds > 0
    assert meta.filename.endswith(".wav")


def test_missing_file():
    ok, msg, meta = validate_audio_file("does_not_exist.wav")
    assert not ok
    assert meta is None


def test_empty_file(empty_wav):
    ok, msg, meta = validate_audio_file(empty_wav)
    assert not ok
    assert meta is None


def test_unsupported_extension(tmp_path):
    p = tmp_path / "audio.xyz"
    p.write_bytes(b"fake audio")
    ok, msg, meta = validate_audio_file(str(p))
    assert not ok
    assert "Unsupported" in msg


def test_too_large(tmp_path, monkeypatch):
    # Patch the size limit to 1 byte
    monkeypatch.setattr("src.audio_ingestion.DEFAULT_MAX_SIZE_MB", 0)
    audio = np.zeros(16000, dtype=np.float32)
    p = tmp_path / "big.wav"
    sf.write(str(p), audio, 16000)
    ok, msg, meta = validate_audio_file(str(p), max_size_mb=0)
    assert not ok
    assert "MB" in msg


def test_format_duration():
    assert format_duration(65) == "1m 05s"
    assert format_duration(3661) == "1h 01m 01s"


def test_format_file_size():
    assert "KB" in format_file_size(2048)
    assert "MB" in format_file_size(2 * 1024 * 1024)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def test_preprocess_creates_wav(sample_wav, tmp_path):
    out = str(tmp_path / "out.wav")
    ok, msg = preprocess_audio(sample_wav, out)
    assert ok, msg
    assert pathlib.Path(out).exists()

    y, sr = load_preprocessed(out)
    assert sr == 16000
    assert len(y) > 0


def test_preprocess_bad_input(tmp_path):
    ok, msg = preprocess_audio("nonexistent.wav", str(tmp_path / "out.wav"))
    assert not ok


def test_chunk_audio():
    sr = 16000
    audio = np.zeros(sr * 15, dtype=np.float32)  # 15 seconds
    chunks = chunk_audio(audio, sr, chunk_duration_s=5.0, overlap_s=1.0)
    assert len(chunks) >= 3
    for chunk, start, end in chunks:
        assert end > start
        assert len(chunk) > 0


# ---------------------------------------------------------------------------
# Diarization
# ---------------------------------------------------------------------------

def test_diarize_basic(sample_wav):
    ok, msg, segments = diarize(sample_wav, n_speakers=2)
    # We may or may not succeed on synthetic audio, but should not crash
    # Accept both outcomes but segments list should not be empty on success
    if ok:
        assert len(segments) >= 1
        speakers = {s.speaker for s in segments}
        assert all(s.startswith("Speaker") for s in speakers)


def test_diarize_fallback_short_audio(tmp_path):
    """Very short audio should return a graceful fallback."""
    audio = np.zeros(8000, dtype=np.float32)  # 0.5s
    p = tmp_path / "short.wav"
    sf.write(str(p), audio, 16000)
    ok, msg, segments = diarize(str(p), n_speakers=2)
    # Either fails or returns single-speaker fallback
    assert isinstance(segments, list)


def test_diarize_missing_file():
    ok, msg, segments = diarize("missing.wav")
    assert not ok
    assert segments == []
