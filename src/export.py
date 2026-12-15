"""Export meeting results to Markdown, JSON, plain text, and CSV."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from typing import Optional

from .schemas import MeetingAnalysis, MeetingJob, MeetingTranscript

DISCLAIMER = (
    "⚠️  AI-generated content — requires human review before distribution. "
    "Claims may be incomplete or incorrect."
)


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def to_markdown(
    job: MeetingJob,
    transcript: Optional[MeetingTranscript],
    analysis: Optional[MeetingAnalysis],
) -> str:
    title = job.title or "Meeting Report"
    lines = [
        f"# {title}",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        f"**Meeting ID:** `{job.meeting_id}`  ",
        f"**Status:** {job.status.value}  ",
    ]

    if job.audio_metadata:
        m = job.audio_metadata
        lines += [
            f"**File:** {m.filename}  ",
            f"**Duration:** {_fmt_time(m.duration_seconds)}  ",
            f"**Sample rate:** {m.sample_rate} Hz  ",
            "",
        ]

    lines += ["", f"*{DISCLAIMER}*", ""]

    if analysis:
        lines += ["---", "## Executive Summary", "", analysis.executive_summary, ""]

        if analysis.main_topics:
            lines += ["## Main Topics", ""]
            for t in analysis.main_topics:
                lines.append(f"- {t}")
            lines.append("")

        if analysis.decisions:
            lines += ["## Decisions", ""]
            for d in analysis.decisions:
                note = f" _(confidence: {d.confidence_note})_" if d.confidence_note else ""
                lines.append(f"- {d.description}{note}")
                for ev in d.evidence:
                    lines.append(f"  - Evidence [{_fmt_time(ev.start)}] {ev.speaker or ''}: *{ev.text}*")
            lines.append("")

        if analysis.action_items:
            lines += ["## Action Items", ""]
            for a in analysis.action_items:
                lines.append(f"- **{a.description}**")
                lines.append(f"  - Owner: {a.owner} | Deadline: {a.deadline} | Status: {a.status}")
                for ev in a.evidence:
                    lines.append(f"  - Evidence [{_fmt_time(ev.start)}] {ev.speaker or ''}: *{ev.text}*")
            lines.append("")

        if analysis.open_questions:
            lines += ["## Open Questions", ""]
            for q in analysis.open_questions:
                by = f" (raised by {q.raised_by})" if q.raised_by else ""
                lines.append(f"- {q.text}{by}")
            lines.append("")

        if analysis.risks:
            lines += ["## Risks & Concerns", ""]
            for r in analysis.risks:
                by = f" (raised by {r.raised_by})" if r.raised_by else ""
                lines.append(f"- {r.description}{by}")
            lines.append("")

        if analysis.follow_ups:
            lines += ["## Follow-ups", ""]
            for f_ in analysis.follow_ups:
                lines.append(f"- {f_}")
            lines.append("")

        if analysis.warnings:
            lines += ["## Warnings", ""]
            for w in analysis.warnings:
                lines.append(f"> ⚠️ {w}")
            lines.append("")

    if transcript:
        lines += ["---", "## Transcript", ""]
        for turn in transcript.speaker_turns:
            ts = _fmt_time(turn.start)
            lines.append(f"**{turn.speaker}** [{ts}]")
            lines.append(f"> {turn.text}")
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------

def to_json(
    job: MeetingJob,
    transcript: Optional[MeetingTranscript],
    analysis: Optional[MeetingAnalysis],
) -> str:
    data = {
        "meeting_id": job.meeting_id,
        "title": job.title,
        "status": job.status.value,
        "generated_at": datetime.now().isoformat(),
        "disclaimer": DISCLAIMER,
        "audio_metadata": job.audio_metadata.model_dump() if job.audio_metadata else None,
        "analysis": json.loads(analysis.model_dump_json()) if analysis else None,
        "transcript_summary": {
            "language": transcript.language,
            "segment_count": len(transcript.segments),
            "speakers": transcript.speakers,
            "stt_model": transcript.stt_model,
        } if transcript else None,
    }
    return json.dumps(data, indent=2, default=str)


# ---------------------------------------------------------------------------
# Plain text transcript
# ---------------------------------------------------------------------------

def to_plain_text(transcript: MeetingTranscript, job: Optional[MeetingJob] = None) -> str:
    title = (job.title if job else None) or "Meeting Transcript"
    lines = [title, "=" * len(title), "", f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ""]

    turns = transcript.speaker_turns
    if not turns:
        # Fall back to individual segments
        for seg in transcript.segments:
            ts = _fmt_time(seg.start)
            spk = seg.speaker or "Unknown"
            lines.append(f"[{ts}] {spk}:")
            lines.append(seg.text)
            lines.append("")
    else:
        for turn in turns:
            ts = _fmt_time(turn.start)
            lines.append(f"[{ts}] {turn.speaker}:")
            lines.append(turn.text)
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CSV action items
# ---------------------------------------------------------------------------

def to_csv_action_items(analysis: MeetingAnalysis) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Description", "Owner", "Deadline", "Status", "Evidence"])

    for a in analysis.action_items:
        evidence_text = "; ".join(
            f"[{_fmt_time(ev.start)}] {ev.text}" for ev in a.evidence
        )
        writer.writerow([a.description, a.owner, a.deadline, a.status, evidence_text])

    return output.getvalue()
