"""
Pipeline coordinator: runs all stages in sequence, persisting state.
Designed to be called from a background thread so the UI stays responsive.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import tempfile
import time
from datetime import datetime
from typing import Callable, Optional

from .alignment import assign_speakers
from .analysis import analyze
from .audio_ingestion import validate_audio_file
from .audio_preprocessing import preprocess_audio
from .diarization import diarize
from .evidence import validate_evidence
from .schemas import MeetingJob, ProcessingStatus, StageResult
from .storage import job_dir, save_analysis, save_job, save_transcript
from .transcription import transcribe

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")


StatusCallback = Callable[[str, str], None]  # (stage, message)


def _stage(job: MeetingJob, stage: str, status: ProcessingStatus, msg: str, cb: Optional[StatusCallback]):
    job.status = status
    job.updated_at = datetime.now()
    if cb:
        cb(stage, msg)
    save_job(job)


def _record_stage(job: MeetingJob, stage: str, success: bool, duration: float, error: Optional[str] = None):
    result = StageResult(
        stage=stage,
        status="success" if success else "failed",
        duration_seconds=round(duration, 2),
        error=error,
    )
    job.stage_results = [r for r in job.stage_results if r.stage != stage]
    job.stage_results.append(result)


def run_pipeline(
    job: MeetingJob,
    source_audio_path: str,
    status_callback: Optional[StatusCallback] = None,
    n_speakers: Optional[int] = None,
    whisper_model: str = WHISPER_MODEL,
    ollama_model: str = OLLAMA_MODEL,
) -> MeetingJob:
    """
    Execute the full pipeline for a meeting job.
    Updates and persists job state at each stage.
    """
    cb = status_callback

    # ---- Stage 1: Validate ------------------------------------------------
    _stage(job, "validate", ProcessingStatus.VALIDATING, "Validating audio…", cb)
    t0 = time.time()
    ok, msg, meta = validate_audio_file(source_audio_path)
    _record_stage(job, "validate", ok, time.time() - t0, None if ok else msg)

    if not ok:
        job.status = ProcessingStatus.FAILED
        job.error_message = msg
        save_job(job)
        return job

    job.audio_metadata = meta
    if not job.title:
        job.title = pathlib.Path(source_audio_path).stem

    # ---- Stage 2: Copy audio ----------------------------------------------
    dest_audio = job_dir(job.meeting_id) / f"original{pathlib.Path(source_audio_path).suffix}"
    if not dest_audio.exists():
        shutil.copy2(source_audio_path, dest_audio)
    job.audio_path = str(dest_audio)
    save_job(job)

    # ---- Stage 3: Preprocess ----------------------------------------------
    _stage(job, "preprocess", ProcessingStatus.PREPROCESSING, "Preprocessing audio…", cb)
    t0 = time.time()
    preprocessed_path = str(job_dir(job.meeting_id) / "preprocessed.wav")
    ok, msg = preprocess_audio(str(dest_audio), preprocessed_path)
    _record_stage(job, "preprocess", ok, time.time() - t0, None if ok else msg)

    if not ok:
        job.status = ProcessingStatus.FAILED
        job.error_message = msg
        save_job(job)
        return job

    job.preprocessed_path = preprocessed_path
    save_job(job)

    # ---- Stage 4: Transcribe ----------------------------------------------
    from .transcription import _model_cache  # check if model already loaded
    _model_sizes = {"tiny": "~75 MB", "base": "~145 MB", "small": "~460 MB",
                    "medium": "~1.5 GB", "large-v3": "~3 GB"}
    if whisper_model not in _model_cache:
        _download_note = f" — first use: downloading {_model_sizes.get(whisper_model, 'model')} on first run"
    else:
        _download_note = ""
    _stage(job, "transcribe", ProcessingStatus.TRANSCRIBING,
           f"Transcribing with Whisper ({whisper_model}){_download_note}…", cb)
    t0 = time.time()
    ok, msg, transcript = transcribe(preprocessed_path, job.meeting_id, model_size=whisper_model)
    _record_stage(job, "transcribe", ok, time.time() - t0, None if ok else msg)

    if not ok or transcript is None:
        job.status = ProcessingStatus.FAILED
        job.error_message = msg
        save_job(job)
        return job

    # ---- Stage 5: Diarize -------------------------------------------------
    _stage(job, "diarize", ProcessingStatus.DIARIZING, "Identifying speakers…", cb)
    t0 = time.time()
    dia_ok, dia_msg, dia_segments = diarize(preprocessed_path, n_speakers=n_speakers)
    _record_stage(job, "diarize", dia_ok, time.time() - t0, None if dia_ok else dia_msg)

    if not dia_ok:
        transcript.diarization_failed = True
        transcript.diarization_warning = dia_msg
        job.warnings.append(f"Diarization failed: {dia_msg}")

    # ---- Stage 6: Align ---------------------------------------------------
    _stage(job, "align", ProcessingStatus.ALIGNING, "Aligning transcript and speakers…", cb)
    # Always call assign_speakers — even with empty dia_segments it builds
    # speaker_turns and sets speaker="Unknown" on each segment, which is
    # required for the transcript viewer and export functions.
    transcript = assign_speakers(transcript, dia_segments)
    transcript.diarization_model = "mfcc-agglomerative-clustering"

    transcript_path = save_transcript(job.meeting_id, transcript)
    job.transcript_path = transcript_path
    save_job(job)

    # ---- Stage 7: Analyze -------------------------------------------------
    _stage(job, "analyze", ProcessingStatus.ANALYZING, f"Analyzing with {ollama_model}…", cb)
    t0 = time.time()
    llm_ok, llm_msg, analysis = analyze(transcript, job.meeting_id, model=ollama_model)
    _record_stage(job, "analyze", llm_ok, time.time() - t0, None if llm_ok else llm_msg)

    if not llm_ok:
        job.warnings.append(f"LLM analysis warning: {llm_msg}")

    # ---- Stage 8: Validate output -----------------------------------------
    _stage(job, "validate_output", ProcessingStatus.VALIDATING_OUTPUT, "Validating output…", cb)
    ev_ok, ev_errors = validate_evidence(analysis, transcript)
    if not ev_ok:
        for e in ev_errors:
            analysis.warnings.append(f"Evidence validation: {e}")
        job.warnings.append(f"{len(ev_errors)} evidence reference(s) could not be verified.")

    analysis_path = save_analysis(job.meeting_id, analysis)
    job.analysis_path = analysis_path

    # ---- Complete ---------------------------------------------------------
    job.status = ProcessingStatus.COMPLETE
    job.updated_at = datetime.now()
    save_job(job)

    if cb:
        cb("complete", "Pipeline complete.")

    return job
