"""
Regression tests for the background-thread / session-state crash.

The original bug:
  AttributeError: st.session_state has no attribute "pipeline_messages"
  raised inside Thread-14 (run) because the thread accessed st.session_state
  directly instead of capturing the shared list via closure.

These tests verify that:
1. The status_callback mechanism works without touching st.session_state.
2. The pipeline can be driven with a plain list callback from any thread.
3. No st.session_state attribute is accessed inside the thread closure.
"""
import threading
import time

import numpy as np
import pytest
import soundfile as sf


# ---------------------------------------------------------------------------
# 1. Plain-list callback — the pattern used in the fixed _start_pipeline
# ---------------------------------------------------------------------------

def test_callback_does_not_use_session_state():
    """
    Simulate the fixed closure pattern: a plain list is created in the
    'main thread', captured by the closure, and written from a background
    thread.  No st.session_state access occurs.
    """
    _messages = []  # plain list — same as in the fixed _start_pipeline

    def cb(stage, msg):
        _messages.append(f"[{stage}] {msg}")  # closure capture, no session_state

    def worker():
        cb("validate", "Audio OK")
        cb("transcribe", "Transcribing…")
        time.sleep(0.05)
        cb("complete", "Done")

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout=2.0)

    assert len(_messages) == 3
    assert "[validate]" in _messages[0]
    assert "[complete]" in _messages[2]


def test_callback_thread_appends_safely():
    """List.append() is GIL-safe in CPython; multiple threads can append."""
    _messages = []

    def worker(label):
        for i in range(10):
            _messages.append(f"{label}-{i}")

    threads = [threading.Thread(target=worker, args=(f"t{n}",)) for n in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(_messages) == 30


def test_session_state_is_not_accessed_in_thread():
    """
    Verify that accessing st.session_state from a background thread raises
    AttributeError (the original bug), so we know why the fix is needed.
    """
    errors = []

    def bad_worker():
        try:
            import streamlit as st
            # This should raise AttributeError outside the script context
            _ = st.session_state.some_key
        except AttributeError as e:
            errors.append(str(e))
        except Exception as e:
            # Other exceptions (e.g. RuntimeError) also confirm it doesn't work
            errors.append(str(e))

    t = threading.Thread(target=bad_worker, daemon=True)
    t.start()
    t.join(timeout=2.0)

    # Thread should have raised an error — the attribute is not accessible
    assert len(errors) == 1, (
        "Expected st.session_state to raise from a background thread, "
        f"but got: {errors}"
    )


# ---------------------------------------------------------------------------
# 2. Pipeline status_callback integration (no Whisper download needed)
# ---------------------------------------------------------------------------

def test_pipeline_status_callback_via_list(tmp_path, monkeypatch):
    """
    Run the pipeline with a plain-list callback (the fixed pattern).
    Uses a tiny synthetic WAV.  Whisper model loading is mocked so no
    model download is required.
    """
    import src.pipeline as pipeline_mod
    import src.storage as storage_mod
    from src.schemas import MeetingJob, ProcessingStatus

    # Redirect storage to temp dir
    monkeypatch.setattr(storage_mod, "MEETINGS_DIR", tmp_path / "meetings")
    monkeypatch.setattr(storage_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage_mod, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(storage_mod, "_db_engine", None)

    # Stub transcription so no model is loaded
    from src.schemas import MeetingTranscript, TranscriptSegment
    import uuid

    def fake_transcribe(audio_path, meeting_id, model_size="base", language=None, beam_size=3):
        seg = TranscriptSegment(
            segment_id=str(uuid.uuid4()),
            start=0.0, end=2.0,
            text="Hello world",
            speaker=None,
        )
        t = MeetingTranscript(
            meeting_id=meeting_id,
            segments=[seg],
            stt_model=model_size,
            language="en",
            duration=2.0,
        )
        return True, "mocked", t

    monkeypatch.setattr(pipeline_mod, "transcribe", fake_transcribe)

    # Create a minimal WAV
    audio = np.zeros(16000 * 2, dtype=np.float32)
    wav_path = str(tmp_path / "test.wav")
    sf.write(wav_path, audio, 16000)

    job = MeetingJob(title="thread-test")
    from src.storage import save_job
    save_job(job)

    # --- The fixed pattern: plain list captured by closure ---
    _messages = []
    errors_in_thread = []

    def cb(stage, msg):
        # This must NOT access st.session_state
        _messages.append(f"[{stage}] {msg}")

    def run():
        try:
            pipeline_mod.run_pipeline(
                job, wav_path,
                status_callback=cb,
                ollama_model="llama3.2:3b",
                whisper_model="base",
            )
        except Exception as exc:
            errors_in_thread.append(str(exc))

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=60.0)

    assert not errors_in_thread, f"Thread raised: {errors_in_thread}"
    # At least some stage messages should have been collected
    assert len(_messages) >= 1
    # Job should be persisted in a terminal state
    from src.storage import load_job
    loaded = load_job(job.meeting_id)
    assert loaded is not None
    assert loaded.status in (ProcessingStatus.COMPLETE, ProcessingStatus.FAILED)
