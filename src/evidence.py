"""Evidence reference validation and cross-linking."""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

from .schemas import MeetingAnalysis, MeetingTranscript


def build_valid_segment_ids(transcript: MeetingTranscript) -> Set[str]:
    return {seg.segment_id for seg in transcript.segments}


def validate_evidence(
    analysis: MeetingAnalysis, transcript: MeetingTranscript
) -> Tuple[bool, List[str]]:
    """
    Check that every EvidenceReference in the analysis points to a real
    segment ID.  Returns (all_valid, list_of_errors).
    """
    valid_ids = build_valid_segment_ids(transcript)
    errors: List[str] = []

    def check(refs, context: str):
        for ref in refs:
            if ref.segment_id not in valid_ids:
                errors.append(f"{context}: segment_id '{ref.segment_id[:8]}…' not found in transcript")

    for d in analysis.decisions:
        check(d.evidence, f"Decision '{d.description[:40]}'")

    for a in analysis.action_items:
        check(a.evidence, f"ActionItem '{a.description[:40]}'")

    for q in analysis.open_questions:
        check(q.evidence, f"Question '{q.text[:40]}'")

    for r in analysis.risks:
        check(r.evidence, f"Risk '{r.description[:40]}'")

    return len(errors) == 0, errors


def get_evidence_map(transcript: MeetingTranscript) -> Dict[str, dict]:
    """Return a dict of segment_id → {text, start, end, speaker}."""
    return {
        seg.segment_id: {
            "text": seg.text,
            "start": seg.start,
            "end": seg.end,
            "speaker": seg.speaker,
        }
        for seg in transcript.segments
    }


def find_segment_by_id(transcript: MeetingTranscript, segment_id: str):
    """Return the TranscriptSegment matching segment_id, or None."""
    for seg in transcript.segments:
        if seg.segment_id == segment_id:
            return seg
    return None
