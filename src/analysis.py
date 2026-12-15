"""
Structured meeting analysis via Ollama LLM.
Falls back to basic rule-based extraction if Ollama is unavailable or returns
unrecoverable output.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from .schemas import (
    ActionItem,
    Decision,
    EvidenceReference,
    MeetingAnalysis,
    MeetingTranscript,
    OpenQuestion,
    Risk,
)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

# Characters per chunk sent to the LLM (~2 k tokens for llama3.2:3b at 4 chars/tok).
# Smaller chunks are more reliable for small models.
MAX_CHUNK_CHARS = 8000
MAX_RETRIES = 1  # re-attempt JSON parse once per chunk


# ---------------------------------------------------------------------------
# Transcript formatting / chunking
# ---------------------------------------------------------------------------

def _transcript_lines(transcript: MeetingTranscript) -> List[str]:
    lines = []
    for seg in transcript.segments:
        spk = seg.speaker or "Unknown"
        t = f"[{seg.start:.1f}s-{seg.end:.1f}s]"
        lines.append(f"[{seg.segment_id[:8]}] {spk} {t}: {seg.text}")
    return lines


def format_transcript_for_llm(transcript: MeetingTranscript, max_chars: int = MAX_CHUNK_CHARS) -> str:
    """Return the whole transcript as a single string, capped at max_chars."""
    full = "\n".join(_transcript_lines(transcript))
    if len(full) > max_chars:
        full = full[:max_chars] + "\n[... transcript truncated ...]"
    return full


def _chunk_transcript(transcript: MeetingTranscript, chunk_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    """Split transcript lines into chunks of at most chunk_chars each."""
    lines = _transcript_lines(transcript)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for line in lines:
        line_len = len(line) + 1  # +1 for newline
        if current_len + line_len > chunk_chars and current:
            chunks.append("\n".join(current))
            current = []
            current_len = 0
        current.append(line)
        current_len += line_len
    if current:
        chunks.append("\n".join(current))
    return chunks if chunks else ["\n".join(lines)]


def _build_segment_index(transcript: MeetingTranscript) -> Dict[str, Any]:
    return {seg.segment_id: seg for seg in transcript.segments}


def _build_id_prefix_index(transcript: MeetingTranscript) -> Dict[str, str]:
    return {seg.segment_id[:8]: seg.segment_id for seg in transcript.segments}


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a meeting intelligence assistant. Extract structured information from \
meeting transcripts.

RULES:
1. Never invent owners, deadlines, or commitments not stated in the transcript.
2. If no owner is identifiable, set owner to "Unassigned".
3. If no deadline is stated, set deadline to "Not specified".
4. Only mark something as a Decision if it was explicitly agreed upon.
5. Each evidence_segment_ids entry must be a real 8-character ID from the transcript.
6. Return ONLY valid JSON — no markdown fences, no commentary, no preamble.
"""

USER_TEMPLATE = """\
Analyze this meeting transcript excerpt and return a JSON object with this structure:

{{
  "executive_summary": "2-3 sentence summary",
  "main_topics": ["topic1"],
  "decisions": [{{"description": "...", "evidence_segment_ids": ["8charID"], "confidence_note": null}}],
  "action_items": [{{"description": "...", "owner": "Speaker N or Unassigned", "deadline": "date or Not specified", "status": "Open", "evidence_segment_ids": ["8charID"], "confidence_note": null}}],
  "open_questions": [{{"text": "...", "raised_by": "Speaker N or Unknown", "evidence_segment_ids": ["8charID"]}}],
  "risks": [{{"description": "...", "raised_by": "Speaker N or Unknown", "evidence_segment_ids": ["8charID"]}}],
  "follow_ups": ["item1"],
  "warnings": []
}}

TRANSCRIPT:
{transcript}
"""


# ---------------------------------------------------------------------------
# LLM call with failure classification
# ---------------------------------------------------------------------------

# Failure kinds returned by _call_ollama
_KIND_OK = "ok"
_KIND_CONN = "connection_error"
_KIND_TIMEOUT = "timeout"
_KIND_OTHER = "llm_error"


def _call_ollama(transcript_text: str, model: str) -> Tuple[str, str, str]:
    """
    Call Ollama and return (kind, human_message, raw_response).
    kind is one of _KIND_OK, _KIND_CONN, _KIND_TIMEOUT, _KIND_OTHER.
    """
    import ollama  # type: ignore

    prompt = USER_TEMPLATE.format(transcript=transcript_text)
    try:
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.1, "num_predict": 2048},
        )
        content = response["message"]["content"]
        return _KIND_OK, "LLM response received", content
    except Exception as exc:
        msg = str(exc)
        if "connect" in msg.lower() or "refused" in msg.lower() or "not found" in msg.lower():
            return _KIND_CONN, f"Cannot reach Ollama ({msg})", ""
        if "timeout" in msg.lower():
            return _KIND_TIMEOUT, f"Ollama timed out ({msg})", ""
        return _KIND_OTHER, f"Ollama error: {msg}", ""


# ---------------------------------------------------------------------------
# JSON extraction — bracket-counting is the most reliable approach
# ---------------------------------------------------------------------------

def _extract_json(raw: str) -> Optional[Dict]:
    """Try to parse JSON from a raw LLM response using multiple strategies."""
    if not raw:
        return None

    # 1. Direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # 2. Strip markdown fences then parse
    stripped = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # 3. Bracket-counting: find the outermost balanced { ... }
    start = raw.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escape = False
        for i, ch in enumerate(raw[start:], start):
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = raw[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break

    # 4. Try stripping trailing garbage after last }
    last_brace = raw.rfind("}")
    if last_brace != -1 and start != -1:
        candidate = raw[start : last_brace + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# Evidence resolution
# ---------------------------------------------------------------------------

def _resolve_evidence(
    ids: List[str],
    prefix_index: Dict[str, str],
    segment_index: Dict[str, Any],
) -> List[EvidenceReference]:
    refs = []
    for id_or_prefix in ids:
        prefix = id_or_prefix[:8]
        full_id = prefix_index.get(prefix, id_or_prefix)
        seg = segment_index.get(full_id)
        if seg is None:
            for sid, s in segment_index.items():
                if sid.startswith(prefix):
                    seg = s
                    break
        if seg:
            refs.append(
                EvidenceReference(
                    segment_id=seg.segment_id,
                    start=seg.start,
                    end=seg.end,
                    text=seg.text,
                    speaker=seg.speaker,
                )
            )
    return refs


# ---------------------------------------------------------------------------
# LLM result dict → schema
# ---------------------------------------------------------------------------

def _build_analysis(
    data: Dict,
    meeting_id: str,
    transcript: MeetingTranscript,
    model: str,
    warnings: List[str],
) -> MeetingAnalysis:
    seg_index = _build_segment_index(transcript)
    pfx_index = _build_id_prefix_index(transcript)

    decisions = [
        Decision(
            description=d.get("description", ""),
            evidence=_resolve_evidence(d.get("evidence_segment_ids", []), pfx_index, seg_index),
            confidence_note=d.get("confidence_note"),
        )
        for d in data.get("decisions", [])
        if d.get("description")
    ]

    action_items = [
        ActionItem(
            description=a.get("description", ""),
            owner=a.get("owner", "Unassigned") or "Unassigned",
            deadline=a.get("deadline", "Not specified") or "Not specified",
            status=a.get("status", "Open"),
            evidence=_resolve_evidence(a.get("evidence_segment_ids", []), pfx_index, seg_index),
            confidence_note=a.get("confidence_note"),
        )
        for a in data.get("action_items", [])
        if a.get("description")
    ]

    questions = [
        OpenQuestion(
            text=q.get("text", ""),
            raised_by=q.get("raised_by"),
            evidence=_resolve_evidence(q.get("evidence_segment_ids", []), pfx_index, seg_index),
        )
        for q in data.get("open_questions", [])
        if q.get("text")
    ]

    risks = [
        Risk(
            description=r.get("description", ""),
            raised_by=r.get("raised_by"),
            evidence=_resolve_evidence(r.get("evidence_segment_ids", []), pfx_index, seg_index),
        )
        for r in data.get("risks", [])
        if r.get("description")
    ]

    all_warnings = warnings + [w for w in (data.get("warnings") or []) if w]

    return MeetingAnalysis(
        meeting_id=meeting_id,
        executive_summary=data.get("executive_summary") or "No summary generated.",
        main_topics=data.get("main_topics") or [],
        decisions=decisions,
        action_items=action_items,
        open_questions=questions,
        risks=risks,
        follow_ups=data.get("follow_ups") or [],
        llm_model=model,
        warnings=all_warnings,
    )


# ---------------------------------------------------------------------------
# Chunk merging
# ---------------------------------------------------------------------------

def _merge_chunk_dicts(chunks: List[Dict]) -> Dict:
    """Merge a list of per-chunk JSON dicts into one unified dict."""
    if len(chunks) == 1:
        return chunks[0]

    summaries = [c.get("executive_summary", "") for c in chunks if c.get("executive_summary")]
    merged_summary = " ".join(summaries)
    if len(merged_summary) > 600:
        # Keep first and last segment of summary to stay concise
        merged_summary = summaries[0] + " ... " + summaries[-1]

    # Deduplicate topics preserving order
    seen_topics: set = set()
    topics: List[str] = []
    for c in chunks:
        for t in c.get("main_topics") or []:
            if t.lower() not in seen_topics:
                seen_topics.add(t.lower())
                topics.append(t)

    decisions = [d for c in chunks for d in (c.get("decisions") or [])]
    action_items = [a for c in chunks for a in (c.get("action_items") or [])]
    open_questions = [q for c in chunks for q in (c.get("open_questions") or [])]
    risks = [r for c in chunks for r in (c.get("risks") or [])]

    seen_fu: set = set()
    follow_ups: List[str] = []
    for c in chunks:
        for f in (c.get("follow_ups") or []):
            if f.lower() not in seen_fu:
                seen_fu.add(f.lower())
                follow_ups.append(f)

    warnings = [w for c in chunks for w in (c.get("warnings") or [])]

    return {
        "executive_summary": merged_summary or "No summary generated.",
        "main_topics": topics,
        "decisions": decisions,
        "action_items": action_items,
        "open_questions": open_questions,
        "risks": risks,
        "follow_ups": follow_ups,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Analyze one chunk with retries
# ---------------------------------------------------------------------------

def _analyze_chunk(
    chunk_text: str,
    model: str,
    chunk_num: int,
    total_chunks: int,
) -> Tuple[bool, str, Optional[Dict]]:
    """
    Call Ollama for one chunk, retrying on malformed JSON.
    Returns (ollama_ok, message, data_dict_or_None).
    ollama_ok=True means Ollama connected and responded (even if JSON was bad).
    """
    for attempt in range(MAX_RETRIES + 1):
        kind, msg, raw = _call_ollama(chunk_text, model)

        if kind != _KIND_OK:
            return False, msg, None  # connection/timeout — no point retrying

        data = _extract_json(raw)
        if data is not None:
            return True, f"Chunk {chunk_num}/{total_chunks} parsed OK", data

        # Malformed JSON — log and retry once
        if attempt < MAX_RETRIES:
            continue

    return True, f"Chunk {chunk_num}/{total_chunks}: LLM returned malformed JSON after {MAX_RETRIES + 1} attempts", None


# ---------------------------------------------------------------------------
# Fallback: rule-based extraction
# ---------------------------------------------------------------------------

def _rule_based_analysis(
    transcript: MeetingTranscript,
    meeting_id: str,
    failure_reason: str = "LLM analysis failed",
) -> MeetingAnalysis:
    """
    Basic extraction when LLM is unavailable or returns unrecoverable output.
    """
    action_patterns = re.compile(
        r"\b(will|should|must|need to|going to|action|task|todo|follow.?up)\b",
        re.IGNORECASE,
    )
    question_patterns = re.compile(r"\?$")
    full_text = " ".join(s.text for s in transcript.segments)

    action_items = []
    questions = []
    for seg in transcript.segments:
        if action_patterns.search(seg.text):
            action_items.append(
                ActionItem(
                    description=seg.text.strip(),
                    owner="Unassigned",
                    deadline="Not specified",
                    evidence=[
                        EvidenceReference(
                            segment_id=seg.segment_id,
                            start=seg.start,
                            end=seg.end,
                            text=seg.text,
                            speaker=seg.speaker,
                        )
                    ],
                    confidence_note="Extracted by pattern matching (LLM analysis failed)",
                )
            )
        if question_patterns.search(seg.text.strip()):
            questions.append(
                OpenQuestion(
                    text=seg.text.strip(),
                    raised_by=seg.speaker,
                    evidence=[
                        EvidenceReference(
                            segment_id=seg.segment_id,
                            start=seg.start,
                            end=seg.end,
                            text=seg.text,
                            speaker=seg.speaker,
                        )
                    ],
                )
            )

    topics = list(
        {seg.speaker for seg in transcript.segments if seg.speaker and seg.speaker != "Unknown"}
    ) or ["Meeting discussion"]

    summary = (
        f"Meeting with {len(transcript.speakers)} speaker(s) discussing "
        f"{len(transcript.segments)} transcript segments. "
        "Full LLM analysis was unavailable; results are from pattern matching only."
    )

    return MeetingAnalysis(
        meeting_id=meeting_id,
        executive_summary=summary,
        main_topics=topics[:5],
        action_items=action_items[:10],
        open_questions=questions[:5],
        llm_model="rule-based-fallback",
        warnings=[f"LLM analysis failed: {failure_reason}. Results are from pattern matching and may be incomplete."],
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze(
    transcript: MeetingTranscript,
    meeting_id: str,
    model: str = OLLAMA_MODEL,
) -> Tuple[bool, str, MeetingAnalysis]:
    """
    Run LLM analysis on transcript.  Returns (success, message, analysis).

    success=True  → Ollama responded and produced parseable JSON for at least
                    one chunk; structured fields are from the LLM.
    success=False → Either Ollama could not be reached, or all chunks returned
                    malformed JSON after retries; falls back to rule-based.

    The analysis.warnings field always describes what actually happened.
    """
    start = time.time()
    warnings: List[str] = []

    chunks = _chunk_transcript(transcript, chunk_chars=MAX_CHUNK_CHARS)
    n = len(chunks)
    if n > 1:
        warnings.append(f"Transcript split into {n} chunks for analysis (long recording).")

    good_dicts: List[Dict] = []
    ollama_responded = False
    first_conn_error: Optional[str] = None

    for i, chunk_text in enumerate(chunks, 1):
        ok, msg, data = _analyze_chunk(chunk_text, model, i, n)

        if ok:
            ollama_responded = True
        elif first_conn_error is None:
            first_conn_error = msg

        if data is not None:
            good_dicts.append(data)
        elif ok:
            # Connected but bad JSON — record warning and continue
            warnings.append(f"Chunk {i}/{n}: {msg}")

    if not good_dicts:
        # Nothing parseable — fall back
        reason = first_conn_error or ("LLM returned malformed JSON for all chunks" if ollama_responded else "unknown")
        analysis = _rule_based_analysis(transcript, meeting_id, failure_reason=reason)
        analysis.warnings = warnings + analysis.warnings
        return False, reason, analysis

    # Build merged result
    merged = _merge_chunk_dicts(good_dicts)
    if len(good_dicts) < n:
        warnings.append(f"{n - len(good_dicts)} of {n} chunk(s) could not be parsed and were skipped.")

    analysis = _build_analysis(merged, meeting_id, transcript, model, warnings)
    elapsed = time.time() - start
    return True, f"Analysis complete in {elapsed:.1f}s ({len(good_dicts)}/{n} chunks)", analysis
