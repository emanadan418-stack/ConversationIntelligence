"""Speech-to-text adapter using faster-whisper (CPU-compatible)."""
from __future__ import annotations

import os
import time
import warnings
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Compatibility patch — must run before faster_whisper is imported.
#
# av ≥ 13 removed the `metadata_errors` kwarg from av.open().
# faster-whisper 1.2.1 still passes it, causing:
#   TypeError: open() got an unexpected keyword argument 'metadata_errors'
#
# We wrap av.open to silently absorb the removed argument.
# The kwarg was only used to suppress metadata-parse warnings; removing it
# has no effect on transcription correctness.
# ---------------------------------------------------------------------------
import av as _av

_av_open_original = _av.open


def _av_open_compat(*args, metadata_errors=None, **kwargs):
    """Drop the removed metadata_errors kwarg before forwarding to av.open."""
    return _av_open_original(*args, **kwargs)


_av.open = _av_open_compat

# Suppress noisy HuggingFace symlink warning on Windows
warnings.filterwarnings("ignore", message=".*symlinks.*", category=UserWarning)

from .schemas import MeetingTranscript, TranscriptSegment, WordToken

DEFAULT_MODEL = os.getenv("WHISPER_MODEL", "base")
# Supported sizes (CPU-only machine): tiny, base, small, medium


def _load_model(model_size: str):
    """Load a WhisperModel, caching at module level."""
    from faster_whisper import WhisperModel  # type: ignore
    return WhisperModel(model_size, device="cpu", compute_type="int8")


_model_cache: Dict[str, object] = {}


def get_model(model_size: str = DEFAULT_MODEL):
    """Return a cached WhisperModel (lazy load on first call)."""
    if model_size not in _model_cache:
        _model_cache[model_size] = _load_model(model_size)
    return _model_cache[model_size]


def transcribe(
    audio_path: str,
    meeting_id: str,
    model_size: str = DEFAULT_MODEL,
    language: Optional[str] = None,
    beam_size: int = 3,
) -> Tuple[bool, str, Optional[MeetingTranscript]]:
    """
    Transcribe audio file. Returns (success, message, transcript).
    Accepts a file path string (WAV/FLAC/MP3/…) or a pre-loaded numpy array.
    """
    try:
        model = get_model(model_size)
    except Exception as exc:
        return False, f"Failed to load Whisper model '{model_size}': {exc}", None

    start_time = time.time()
    try:
        segments_iter, info = model.transcribe(
            audio_path,
            beam_size=beam_size,
            language=language,
            word_timestamps=True,
            vad_filter=True,
        )
        raw_segments = list(segments_iter)
    except Exception as exc:
        return False, f"Transcription failed: {exc}", None

    elapsed = time.time() - start_time

    if not raw_segments:
        return (
            False,
            "Transcription produced no segments. The audio may be silent or inaudible.",
            None,
        )

    transcript_segments: List[TranscriptSegment] = []
    for seg in raw_segments:
        words = None
        if seg.words:
            words = [
                WordToken(word=w.word, start=w.start, end=w.end, probability=w.probability)
                for w in seg.words
            ]
        ts = TranscriptSegment(
            start=round(seg.start, 3),
            end=round(seg.end, 3),
            text=seg.text.strip(),
            confidence=getattr(seg, "avg_logprob", None),
            words=words,
        )
        transcript_segments.append(ts)

    duration = info.duration if hasattr(info, "duration") else None
    detected_lang = info.language if hasattr(info, "language") else language

    transcript = MeetingTranscript(
        meeting_id=meeting_id,
        segments=transcript_segments,
        stt_model=model_size,
        stt_config={"beam_size": beam_size, "language": language, "vad_filter": True},
        language=detected_lang,
        duration=duration,
    )

    msg = (
        f"Transcribed {len(transcript_segments)} segments "
        f"in {elapsed:.1f}s (language: {detected_lang or 'auto'})"
    )
    return True, msg, transcript
