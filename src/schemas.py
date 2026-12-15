"""Pydantic schemas for all pipeline artifacts."""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ProcessingStatus(str, Enum):
    PENDING = "pending"
    UPLOADING = "uploading"
    VALIDATING = "validating"
    PREPROCESSING = "preprocessing"
    TRANSCRIBING = "transcribing"
    DIARIZING = "diarizing"
    ALIGNING = "aligning"
    ANALYZING = "analyzing"
    VALIDATING_OUTPUT = "validating_output"
    COMPLETE = "complete"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

class AudioMetadata(BaseModel):
    filename: str
    file_size_bytes: int
    duration_seconds: float
    sample_rate: int
    channels: int
    format: str


# ---------------------------------------------------------------------------
# Transcript
# ---------------------------------------------------------------------------

class WordToken(BaseModel):
    word: str
    start: float
    end: float
    probability: Optional[float] = None


class TranscriptSegment(BaseModel):
    segment_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    start: float
    end: float
    text: str
    speaker: Optional[str] = None  # "Speaker 1", "Speaker 2", …
    confidence: Optional[float] = None
    words: Optional[List[WordToken]] = None
    is_uncertain: bool = False


class SpeakerTurn(BaseModel):
    speaker: str
    start: float
    end: float
    text: str
    segment_ids: List[str] = Field(default_factory=list)


class MeetingTranscript(BaseModel):
    meeting_id: str
    segments: List[TranscriptSegment]
    speaker_turns: List[SpeakerTurn] = Field(default_factory=list)
    stt_model: str
    stt_config: Dict[str, Any] = Field(default_factory=dict)
    diarization_model: Optional[str] = None
    diarization_config: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)
    language: Optional[str] = None
    duration: Optional[float] = None
    speakers: List[str] = Field(default_factory=list)
    diarization_failed: bool = False
    diarization_warning: Optional[str] = None


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

class EvidenceReference(BaseModel):
    segment_id: str
    start: float
    end: float
    text: str
    speaker: Optional[str] = None


class ActionItem(BaseModel):
    action_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    owner: str = "Unassigned"
    deadline: str = "Not specified"
    status: str = "Open"
    evidence: List[EvidenceReference] = Field(default_factory=list)
    confidence_note: Optional[str] = None


class Decision(BaseModel):
    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    evidence: List[EvidenceReference] = Field(default_factory=list)
    confidence_note: Optional[str] = None


class OpenQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    raised_by: Optional[str] = None
    evidence: List[EvidenceReference] = Field(default_factory=list)


class Risk(BaseModel):
    risk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    raised_by: Optional[str] = None
    evidence: List[EvidenceReference] = Field(default_factory=list)


class MeetingAnalysis(BaseModel):
    meeting_id: str
    executive_summary: str
    main_topics: List[str] = Field(default_factory=list)
    decisions: List[Decision] = Field(default_factory=list)
    action_items: List[ActionItem] = Field(default_factory=list)
    open_questions: List[OpenQuestion] = Field(default_factory=list)
    risks: List[Risk] = Field(default_factory=list)
    follow_ups: List[str] = Field(default_factory=list)
    llm_model: str = "unknown"
    created_at: datetime = Field(default_factory=datetime.now)
    warnings: List[str] = Field(default_factory=list)
    transcription_quality_warning: Optional[str] = None


# ---------------------------------------------------------------------------
# Job
# ---------------------------------------------------------------------------

class StageResult(BaseModel):
    stage: str
    status: str  # "success" | "failed" | "skipped"
    duration_seconds: Optional[float] = None
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class MeetingJob(BaseModel):
    meeting_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    status: ProcessingStatus = ProcessingStatus.PENDING
    audio_metadata: Optional[AudioMetadata] = None
    audio_path: Optional[str] = None
    preprocessed_path: Optional[str] = None
    transcript_path: Optional[str] = None
    analysis_path: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    error_message: Optional[str] = None
    stage_results: List[StageResult] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    speaker_names: Dict[str, str] = Field(default_factory=dict)  # label → display name


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

class EvaluationResult(BaseModel):
    meeting_id: str
    wer: Optional[float] = None
    der: Optional[float] = None
    reference_transcript: Optional[str] = None
    hypothesis_transcript: Optional[str] = None
    summary_rubric_score: Optional[float] = None
    action_item_precision: Optional[float] = None
    action_item_recall: Optional[float] = None
    processing_time_seconds: Optional[float] = None
    stage_durations: Dict[str, float] = Field(default_factory=dict)
    notes: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
