"""Audio file validation and metadata extraction."""
from __future__ import annotations

import os
import pathlib
from typing import Optional, Tuple

import librosa
import numpy as np

from .schemas import AudioMetadata

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm"}
DEFAULT_MAX_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "500"))
DEFAULT_MAX_DURATION = int(os.getenv("MAX_DURATION_SECONDS", "7200"))


def validate_audio_file(
    file_path: str,
    max_size_mb: int = DEFAULT_MAX_SIZE_MB,
    max_duration_s: int = DEFAULT_MAX_DURATION,
) -> Tuple[bool, str, Optional[AudioMetadata]]:
    """
    Validate an audio file and return (is_valid, message, metadata).
    Does not modify the file.
    """
    path = pathlib.Path(file_path)

    if not path.exists():
        return False, f"File not found: {file_path}", None

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return False, f"Unsupported format '{ext}'. Supported: {supported}", None

    file_size = path.stat().st_size
    if file_size == 0:
        return False, "File is empty (0 bytes).", None

    size_mb = file_size / (1024 * 1024)
    if size_mb > max_size_mb:
        return False, f"File is {size_mb:.1f} MB, which exceeds the {max_size_mb} MB limit.", None

    try:
        y, sr = librosa.load(str(path), sr=None, mono=False)
    except Exception as exc:
        return False, f"Cannot read audio — file may be corrupted: {exc}", None

    if y.ndim == 1:
        channels = 1
        duration = librosa.get_duration(y=y, sr=sr)
    else:
        channels = y.shape[0]
        duration = librosa.get_duration(y=y[0], sr=sr)

    if duration < 0.5:
        return False, f"Recording is too short ({duration:.2f}s). Minimum is 0.5 seconds.", None

    if duration > max_duration_s:
        limit_h = max_duration_s / 3600
        return False, f"Recording duration ({duration/3600:.2f}h) exceeds the {limit_h:.1f}h limit.", None

    metadata = AudioMetadata(
        filename=path.name,
        file_size_bytes=file_size,
        duration_seconds=round(duration, 3),
        sample_rate=sr,
        channels=channels,
        format=ext.lstrip("."),
    )
    return True, "Valid audio file.", metadata


def format_duration(seconds: float) -> str:
    """Human-readable duration string."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def format_file_size(bytes_: int) -> str:
    """Human-readable file size."""
    for unit in ("B", "KB", "MB", "GB"):
        if bytes_ < 1024:
            return f"{bytes_:.1f} {unit}"
        bytes_ /= 1024
    return f"{bytes_:.1f} TB"
