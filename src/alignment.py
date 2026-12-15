"""
Align transcript segments with diarization speaker turns.
Each transcript segment is assigned the speaker whose diarization segment
has the greatest time overlap with that segment.
"""
from __future__ import annotations

from typing import List, Optional

from .diarization import DiarizationSegment
from .schemas import MeetingTranscript, SpeakerTurn, TranscriptSegment


def _overlap(seg_start: float, seg_end: float, dia_start: float, dia_end: float) -> float:
    """Return the overlap duration between two intervals."""
    return max(0.0, min(seg_end, dia_end) - max(seg_start, dia_start))


def assign_speakers(
    transcript: MeetingTranscript,
    diarization_segments: List[DiarizationSegment],
) -> MeetingTranscript:
    """
    Assign speaker labels to each transcript segment via overlap matching.
    Returns a new MeetingTranscript with speaker fields filled in.
    Also builds speaker_turns from consecutive same-speaker segments.
    """
    updated_segments: List[TranscriptSegment] = []

    for seg in transcript.segments:
        best_speaker: Optional[str] = None
        best_overlap = 0.0

        for dia in diarization_segments:
            ov = _overlap(seg.start, seg.end, dia.start, dia.end)
            if ov > best_overlap:
                best_overlap = ov
                best_speaker = dia.speaker

        # Mark uncertain if overlap is very small relative to segment duration
        seg_duration = seg.end - seg.start
        uncertain = seg_duration > 0.1 and best_overlap < seg_duration * 0.2

        updated_seg = seg.model_copy(
            update={
                "speaker": best_speaker or "Unknown",
                "is_uncertain": uncertain,
            }
        )
        updated_segments.append(updated_seg)

    # Build speaker turns: consecutive segments by same speaker
    speaker_turns = _build_speaker_turns(updated_segments)
    speakers_found = sorted({s.speaker for s in updated_segments if s.speaker and s.speaker != "Unknown"})

    return transcript.model_copy(
        update={
            "segments": updated_segments,
            "speaker_turns": speaker_turns,
            "speakers": speakers_found,
        }
    )


def _build_speaker_turns(segments: List[TranscriptSegment]) -> List[SpeakerTurn]:
    """Group consecutive same-speaker segments into turns."""
    if not segments:
        return []

    turns: List[SpeakerTurn] = []
    current_speaker = segments[0].speaker or "Unknown"
    current_start = segments[0].start
    current_end = segments[0].end
    current_texts: List[str] = [segments[0].text]
    current_ids: List[str] = [segments[0].segment_id]

    for seg in segments[1:]:
        spk = seg.speaker or "Unknown"
        if spk == current_speaker:
            current_end = seg.end
            current_texts.append(seg.text)
            current_ids.append(seg.segment_id)
        else:
            turns.append(
                SpeakerTurn(
                    speaker=current_speaker,
                    start=current_start,
                    end=current_end,
                    text=" ".join(current_texts),
                    segment_ids=current_ids,
                )
            )
            current_speaker = spk
            current_start = seg.start
            current_end = seg.end
            current_texts = [seg.text]
            current_ids = [seg.segment_id]

    # Flush final turn
    turns.append(
        SpeakerTurn(
            speaker=current_speaker,
            start=current_start,
            end=current_end,
            text=" ".join(current_texts),
            segment_ids=current_ids,
        )
    )

    return turns


def apply_speaker_renames(
    transcript: MeetingTranscript,
    renames: dict,  # {"Speaker 1": "Alice", "Speaker 2": "Bob"}
) -> MeetingTranscript:
    """Apply user-supplied display name overrides to all segments and turns."""
    if not renames:
        return transcript

    new_segments = [
        seg.model_copy(update={"speaker": renames.get(seg.speaker, seg.speaker)})
        for seg in transcript.segments
    ]
    new_turns = [
        turn.model_copy(update={"speaker": renames.get(turn.speaker, turn.speaker)})
        for turn in transcript.speaker_turns
    ]
    new_speakers = [renames.get(s, s) for s in transcript.speakers]

    return transcript.model_copy(
        update={"segments": new_segments, "speaker_turns": new_turns, "speakers": new_speakers}
    )
