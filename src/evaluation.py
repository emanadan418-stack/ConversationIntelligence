"""
Evaluation metrics: WER, DER, and operational stats.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from .schemas import EvaluationResult, MeetingTranscript


# ---------------------------------------------------------------------------
# WER
# ---------------------------------------------------------------------------

def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Word Error Rate using dynamic programming.
    Returns WER in [0, 1] (1.0 = complete mismatch).
    Requires jiwer if available; falls back to basic edit distance.
    """
    try:
        from jiwer import wer as jiwer_wer  # type: ignore
        return float(jiwer_wer(reference, hypothesis))
    except ImportError:
        pass

    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    n, m = len(ref_words), len(hyp_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[n][m] / n


# ---------------------------------------------------------------------------
# DER (simplified)
# ---------------------------------------------------------------------------

def compute_der(
    reference_segments: List[Tuple[float, float, str]],  # (start, end, speaker)
    hypothesis_segments: List[Tuple[float, float, str]],
) -> float:
    """
    Simplified DER: ratio of time where speaker assignment disagrees
    over total reference time.  Assumes speakers are pre-mapped.
    """
    if not reference_segments:
        return 0.0

    total_ref = sum(e - s for s, e, _ in reference_segments)
    if total_ref <= 0:
        return 0.0

    error_time = 0.0
    for r_start, r_end, r_spk in reference_segments:
        for h_start, h_end, h_spk in hypothesis_segments:
            overlap = max(0.0, min(r_end, h_end) - max(r_start, h_start))
            if overlap > 0 and r_spk != h_spk:
                error_time += overlap

    return error_time / total_ref


# ---------------------------------------------------------------------------
# Transcript-level stats
# ---------------------------------------------------------------------------

def transcript_stats(transcript: MeetingTranscript) -> Dict:
    total_words = sum(len(s.text.split()) for s in transcript.segments)
    total_chars = sum(len(s.text) for s in transcript.segments)
    speakers = set(s.speaker for s in transcript.segments if s.speaker)
    uncertain = sum(1 for s in transcript.segments if s.is_uncertain)

    return {
        "segment_count": len(transcript.segments),
        "total_words": total_words,
        "total_chars": total_chars,
        "speakers": sorted(speakers),
        "uncertain_segments": uncertain,
        "language": transcript.language,
        "stt_model": transcript.stt_model,
        "diarization_model": transcript.diarization_model or "mfcc-clustering",
        "diarization_failed": transcript.diarization_failed,
    }


def build_evaluation(
    meeting_id: str,
    transcript: MeetingTranscript,
    reference_text: Optional[str] = None,
    stage_durations: Optional[Dict[str, float]] = None,
) -> EvaluationResult:
    hyp_text = " ".join(s.text for s in transcript.segments)

    wer = None
    if reference_text:
        wer = compute_wer(reference_text, hyp_text)

    result = EvaluationResult(
        meeting_id=meeting_id,
        wer=wer,
        reference_transcript=reference_text,
        hypothesis_transcript=hyp_text[:500] + "..." if len(hyp_text) > 500 else hyp_text,
        stage_durations=stage_durations or {},
        notes=[
            "DER requires human-annotated reference segments.",
            "Summary quality requires human rubric evaluation.",
            "No claim of formal WER/DER is made without a documented reference evaluation.",
        ],
    )
    return result
