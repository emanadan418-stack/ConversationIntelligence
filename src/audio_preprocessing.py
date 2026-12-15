"""Audio preprocessing: resample, mono conversion, normalization, chunking."""
from __future__ import annotations

import os
import pathlib
from typing import List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000  # Whisper / diarization target sample rate
TARGET_CHANNELS = 1  # mono


def preprocess_audio(
    input_path: str,
    output_path: str,
    target_sr: int = TARGET_SR,
) -> Tuple[bool, str]:
    """
    Load audio, convert to mono 16-kHz WAV.
    Returns (success, message).
    Saves to output_path.
    """
    try:
        y, sr = librosa.load(str(input_path), sr=target_sr, mono=True)
    except Exception as exc:
        return False, f"Failed to load audio for preprocessing: {exc}"

    if len(y) == 0:
        return False, "Audio array is empty after loading."

    # Peak normalization to avoid clipping
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak * 0.95

    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        sf.write(str(output_path), y, target_sr, subtype="PCM_16")
    except Exception as exc:
        return False, f"Failed to write preprocessed audio: {exc}"

    return True, f"Preprocessed to {output_path.name} ({target_sr} Hz, mono)"


def chunk_audio(
    audio_array: np.ndarray,
    sr: int,
    chunk_duration_s: float = 300.0,
    overlap_s: float = 2.0,
) -> List[Tuple[np.ndarray, float, float]]:
    """
    Split audio into overlapping chunks.
    Returns list of (chunk_array, start_time, end_time).
    """
    total = len(audio_array)
    chunk_size = int(chunk_duration_s * sr)
    overlap_size = int(overlap_s * sr)
    step = chunk_size - overlap_size

    chunks = []
    offset = 0
    while offset < total:
        end = min(offset + chunk_size, total)
        chunk = audio_array[offset:end]
        start_time = offset / sr
        end_time = end / sr
        chunks.append((chunk, start_time, end_time))
        if end >= total:
            break
        offset += step

    return chunks


def load_preprocessed(path: str) -> Tuple[np.ndarray, int]:
    """Load a preprocessed WAV file."""
    y, sr = librosa.load(str(path), sr=None, mono=True)
    return y, sr
