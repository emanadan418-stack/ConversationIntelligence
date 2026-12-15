"""
SQLite-backed persistence for meeting jobs.
Each job gets a directory under data/meetings/{meeting_id}/.
Transcript and analysis are stored as JSON files; metadata in SQLite.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
from datetime import datetime
from typing import List, Optional

from sqlalchemy import Column, DateTime, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session

from .schemas import MeetingAnalysis, MeetingJob, MeetingTranscript, ProcessingStatus

DATA_DIR = pathlib.Path(os.getenv("DATA_DIR", "./data"))
MEETINGS_DIR = DATA_DIR / "meetings"
DB_PATH = DATA_DIR / "conversations.db"


class Base(DeclarativeBase):
    pass


class MeetingRecord(Base):
    __tablename__ = "meetings"
    meeting_id = Column(String, primary_key=True)
    title = Column(String, default="")
    status = Column(String, default="pending")
    audio_path = Column(String, nullable=True)
    preprocessed_path = Column(String, nullable=True)
    transcript_path = Column(String, nullable=True)
    analysis_path = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)
    error_message = Column(String, nullable=True)
    metadata_json = Column(Text, default="{}")  # stores full MeetingJob JSON


def _engine():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{DB_PATH}", echo=False)


def _init_db():
    engine = _engine()
    Base.metadata.create_all(engine)
    return engine


# Lazy engine init
_db_engine = None

def get_engine():
    global _db_engine
    if _db_engine is None:
        _db_engine = _init_db()
    return _db_engine


def job_dir(meeting_id: str) -> pathlib.Path:
    d = MEETINGS_DIR / meeting_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Job CRUD
# ---------------------------------------------------------------------------

def save_job(job: MeetingJob) -> None:
    engine = get_engine()
    job.updated_at = datetime.now()
    with Session(engine) as s:
        existing = s.get(MeetingRecord, job.meeting_id)
        job_json = job.model_dump_json()
        if existing:
            existing.title = job.title
            existing.status = job.status.value
            existing.audio_path = job.audio_path
            existing.preprocessed_path = job.preprocessed_path
            existing.transcript_path = job.transcript_path
            existing.analysis_path = job.analysis_path
            existing.error_message = job.error_message
            existing.updated_at = job.updated_at
            existing.metadata_json = job_json
        else:
            record = MeetingRecord(
                meeting_id=job.meeting_id,
                title=job.title,
                status=job.status.value,
                audio_path=job.audio_path,
                preprocessed_path=job.preprocessed_path,
                transcript_path=job.transcript_path,
                analysis_path=job.analysis_path,
                created_at=job.created_at,
                updated_at=job.updated_at,
                error_message=job.error_message,
                metadata_json=job_json,
            )
            s.add(record)
        s.commit()


def load_job(meeting_id: str) -> Optional[MeetingJob]:
    engine = get_engine()
    with Session(engine) as s:
        record = s.get(MeetingRecord, meeting_id)
        if record is None:
            return None
        return MeetingJob.model_validate_json(record.metadata_json)


def list_jobs() -> List[MeetingJob]:
    engine = get_engine()
    with Session(engine) as s:
        records = s.execute(text("SELECT metadata_json FROM meetings ORDER BY created_at DESC")).fetchall()
        jobs = []
        for (meta,) in records:
            try:
                jobs.append(MeetingJob.model_validate_json(meta))
            except Exception:
                pass
        return jobs


def delete_job(meeting_id: str) -> bool:
    """Delete job record and all associated files."""
    engine = get_engine()
    with Session(engine) as s:
        record = s.get(MeetingRecord, meeting_id)
        if record:
            s.delete(record)
            s.commit()

    job_path = MEETINGS_DIR / meeting_id
    if job_path.exists():
        shutil.rmtree(job_path, ignore_errors=True)
        return True
    return False


# ---------------------------------------------------------------------------
# Artifact persistence
# ---------------------------------------------------------------------------

def save_transcript(meeting_id: str, transcript: MeetingTranscript) -> str:
    path = job_dir(meeting_id) / "transcript.json"
    path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    return str(path)


def load_transcript(path: str) -> Optional[MeetingTranscript]:
    p = pathlib.Path(path)
    if not p.exists():
        return None
    try:
        return MeetingTranscript.model_validate_json(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_analysis(meeting_id: str, analysis: MeetingAnalysis) -> str:
    path = job_dir(meeting_id) / "analysis.json"
    path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    return str(path)


def load_analysis(path: str) -> Optional[MeetingAnalysis]:
    p = pathlib.Path(path)
    if not p.exists():
        return None
    try:
        return MeetingAnalysis.model_validate_json(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def copy_audio(meeting_id: str, source_path: str) -> str:
    """Copy uploaded audio into the job directory and return new path."""
    src = pathlib.Path(source_path)
    dest = job_dir(meeting_id) / f"original{src.suffix}"
    shutil.copy2(src, dest)
    return str(dest)
