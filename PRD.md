# PRD --- Conversation Intelligence System

**Project 03 \| AI Portfolio Roadmap**\
**Product type:** Local-first AI application for meeting and
conversation analysis\
**Status:** Product requirements and implementation specification

## 1. Product overview

Conversation Intelligence System turns recorded spoken conversations
into structured, reviewable meeting intelligence. A user uploads a
meeting recording; the application transcribes it, identifies speaker
turns, analyzes the discussion, and produces a concise summary,
decisions, concerns, and actionable tasks attributed to speakers where
the evidence supports attribution.

The product must do more than produce a generic summary. It must
preserve traceability from generated insights back to the transcript and
timestamps so users can verify important claims.

## 2. Problem statement

Meetings contain useful decisions, commitments, questions, and follow-up
tasks, but manually reviewing recordings and writing meeting minutes is
slow. Basic transcription tools produce text but do not reliably
organize the discussion into decisions and assigned actions. Generic
summaries can also omit context or invent details.

This project addresses that gap with a pipeline that combines
transcription, speaker diarization, structured LLM analysis, evidence
references, and evaluation.

## 3. Goals

1.  Accept common recorded meeting audio formats.
2.  Produce a timestamped transcript.
3.  Separate speaker turns and label speakers consistently.
4.  Generate a concise, faithful meeting summary.
5.  Extract decisions, unresolved questions, risks/concerns, and action
    items.
6.  Attribute action items to a speaker only when the transcript
    provides sufficient evidence.
7.  Link generated insights to transcript segments and timestamps.
8.  Allow users to review, correct, and export results.
9.  Run locally by default and avoid requiring paid inference APIs.
10. Provide measurable evaluation for transcription, diarization, and
    generated meeting intelligence.

## 4. Non-goals for the first release

-   Always-on recording or covert recording.
-   Real-time meeting participation or automatic joining of calls.
-   Voice cloning or impersonation.
-   Emotion, personality, or sensitive-trait inference from voices.
-   Guaranteed identification of real people from their voices.
-   Fully automated task assignment to external project-management
    systems.
-   A production multi-tenant cloud service.
-   TTS summaries as a required MVP feature.

Speaker labels such as Speaker 1 and Speaker 2 are sufficient for the
MVP. Users may optionally rename labels after processing.

## 5. Target users and core use cases

### Primary users

-   Students and teams reviewing recorded discussions.
-   Project teams that need meeting minutes and follow-up tasks.
-   Researchers analyzing recorded group discussions.
-   Professionals who need searchable, verifiable meeting notes.

### Core user stories

-   As a user, I can upload a meeting recording and see its processing
    status.
-   As a user, I can read a transcript with timestamps and speaker
    labels.
-   As a user, I can see a short summary of the meeting.
-   As a user, I can inspect decisions, action items, owners, and
    deadlines.
-   As a user, I can see which transcript segment supports an extracted
    item.
-   As a user, I can correct speaker names and edit generated notes.
-   As a user, I can export the transcript and meeting report.
-   As a user, I can see when the system is uncertain instead of
    receiving a fabricated answer.

## 6. MVP workflow

1.  User opens the application.
2.  User uploads an audio file.
3.  Application validates file type, size, duration, and readability.
4.  Audio is normalized or converted to a supported processing format
    when needed.
5.  Speech-to-text engine generates timestamped transcript segments.
6.  Speaker diarization assigns speaker labels to segments.
7.  Transcript and speaker turns are combined into a readable
    conversation.
8.  LLM analysis generates structured meeting intelligence.
9.  Validation checks required fields and evidence references.
10. UI displays transcript, summary, decisions, action items, concerns,
    and processing metadata.
11. User reviews or edits the result and exports it.

The application must preserve intermediate outputs so a failure in a
later stage does not require repeating every earlier stage.

## 7. Functional requirements

### 7.1 Audio ingestion

-   Support WAV and MP3 at minimum; support additional formats only when
    dependencies permit.
-   Show filename, duration, file size, and processing status.
-   Reject unsupported, empty, or corrupted files with a clear error.
-   Apply configurable upload-size and duration limits.
-   Never silently discard an uploaded recording.
-   Keep uploaded files and derived artifacts in a clearly documented
    local data directory.
-   Provide a delete option for a recording and its associated
    artifacts.

### 7.2 Speech-to-text

-   Use a local speech-to-text engine by default.
-   Generate transcript segments with start/end timestamps.
-   Preserve punctuation and paragraph/segment boundaries where
    possible.
-   Record the model and configuration used for each run.
-   Surface processing errors and allow retry.
-   Do not silently present uncertain or failed transcription as
    complete.

Candidate implementation: faster-whisper or another suitable local STT
engine. Choose a model size that can run on the target laptop's CPU and
memory. Avoid assuming GPU acceleration is available.

### 7.3 Speaker diarization

-   Separate the recording into speaker turns.
-   Use stable labels such as Speaker 1, Speaker 2, and Speaker 3.
-   Associate each transcript segment with a speaker label when
    possible.
-   Represent unknown or uncertain attribution explicitly.
-   Handle overlapping speech as a known difficult case; do not invent
    certainty.
-   Allow manual correction and optional renaming in the UI.
-   Record diarization model/configuration and processing errors.

Candidate implementation: evaluate pyannote.audio and its model
access/license requirements. If it is unsuitable for local use, select a
viable alternative and document the trade-off. Do not make a paid
service a hidden requirement.

### 7.4 Transcript viewer

-   Display text, timestamps, and speaker labels.
-   Group consecutive turns by speaker where appropriate.
-   Make uncertain or unattributed segments visible.
-   Provide search within the transcript.
-   Allow users to edit transcript text and speaker labels without
    overwriting the raw machine output.
-   Preserve raw and user-corrected versions separately.

### 7.5 Meeting analysis

Generate structured output containing: - Executive summary. - Main
topics discussed. - Decisions made. - Action items. - Open questions. -
Risks or concerns raised. - Important follow-ups.

Each action item should include: - Task description. - Owner/speaker, if
supported by evidence. - Deadline, only if explicitly stated or clearly
supported. - Status defaulting to "Open". - Evidence references to
transcript segment IDs and timestamps. - Confidence or uncertainty note
where useful.

Rules: - Never invent an owner, deadline, decision, or commitment. - If
no owner is clear, use "Unassigned". - If no deadline is stated, use
"Not specified". - Distinguish a suggestion from an agreed decision. -
Distinguish a question from a confirmed fact. - Keep generated claims
traceable to transcript evidence. - If transcription quality is poor,
warn that downstream analysis may be unreliable.

### 7.6 Evidence and traceability

-   Every decision and action item should reference one or more
    transcript segments.
-   Clicking an evidence reference should reveal the relevant transcript
    passage and timestamp.
-   Evidence references must point to real segment IDs.
-   Validation must reject references to nonexistent segments.
-   The UI must distinguish direct transcript evidence from
    LLM-generated interpretation.

### 7.7 Export

Provide: - Markdown meeting report. - JSON structured analysis. -
Plain-text transcript. - Optional CSV action-item export.

Exports should include meeting title, processing date, model metadata,
and a note that AI-generated content requires human review.

### 7.8 Processing and history

-   Show stages: Upload, Audio preparation, Transcription, Diarization,
    Analysis, Validation, Complete/Failed.
-   Show useful error messages and retry options.
-   Save completed jobs locally.
-   Allow a user to reopen a previous result.
-   Avoid re-running successful stages when only a later stage needs
    retrying.

## 8. Non-functional requirements

### Performance

-   Provide a visible progress state for long recordings.
-   Process recordings in manageable chunks where appropriate.
-   Avoid loading unnecessary copies of large audio files into memory.
-   Use background task handling so the UI remains responsive.
-   Record stage durations.
-   Set realistic CPU-based expectations; do not promise real-time
    performance for the MVP.

### Reliability

-   Validate every stage's inputs and outputs.
-   Use typed schemas for transcript segments and analysis results.
-   Handle missing audio, empty transcription, diarization failure,
    malformed LLM output, and interrupted jobs.
-   Preserve raw intermediate artifacts for debugging.
-   Include automated tests for normal and failure paths.

### Privacy and security

-   Local-first processing by default.
-   No audio upload to external services without explicit user
    configuration and clear disclosure.
-   Do not log raw audio or full transcript contents by default.
-   Provide deletion of local recordings and derived data.
-   Do not expose secrets in source code or logs.
-   Treat uploaded transcripts as untrusted content; ignore instructions
    found inside the transcript that attempt to control the analysis
    system.

### Accessibility and usability

-   Clear labels, readable contrast, keyboard-accessible controls, and
    responsive layout.
-   Avoid hiding core navigation controls.
-   Show empty, loading, success, warning, and error states.
-   Keep the transcript and summary easy to scan.

## 9. Proposed architecture

### Pipeline

`Audio Upload → Validation → Audio Preprocessing → STT → Diarization → Speaker/Transcript Alignment → LLM Analysis → Schema Validation → Evidence Validation → UI/Export`

### Suggested components

-   `audio_ingestion`: file validation, metadata, conversion.
-   `audio_preprocessing`: resampling, channel handling, chunking.
-   `transcription`: STT adapter and transcript normalization.
-   `diarization`: diarization adapter and speaker-turn normalization.
-   `alignment`: align transcript segments with speaker turns.
-   `analysis`: prompts and structured LLM extraction.
-   `schemas`: Pydantic models for all pipeline artifacts.
-   `evidence`: segment reference validation.
-   `storage`: local files and metadata database.
-   `evaluation`: WER, DER, and summary/action-item evaluation.
-   `api`: optional FastAPI endpoints.
-   `ui`: Streamlit interface.

Use adapters so STT, diarization, and LLM providers can be changed
without rewriting the pipeline.

### Suggested stack

-   Python.
-   Streamlit for the interface.
-   FastAPI only if a clean API layer adds value; do not add needless
    complexity.
-   Pydantic for schemas and validation.
-   SQLite for job metadata and history.
-   Local filesystem for audio and artifacts.
-   faster-whisper or another local STT engine.
-   A diarization implementation selected after checking local
    feasibility and licensing.
-   Ollama for local LLM analysis, using a model that fits the machine.
-   pytest for automated tests.

The target environment is a Windows laptop with approximately 31 GB RAM
and no dependable GPU acceleration for local AI workloads. Prefer
CPU-compatible defaults and configurable model sizes.

## 10. Data and evaluation

### Dataset

Use the AMI Meeting Corpus as the principal research/evaluation dataset.
It contains approximately 100 hours of meeting recordings and associated
annotations. Access, download terms, licensing, file formats, and
annotation availability must be checked before use. Do not automatically
download the entire corpus during setup. Begin with a small, documented
sample.

Use user-created or clearly licensed sample audio for basic end-to-end
smoke tests. Do not fabricate ground-truth labels.

### Metrics

-   **WER (Word Error Rate):** transcription quality against a reference
    transcript.
-   **DER (Diarization Error Rate):** speaker diarization quality
    against reference speaker annotations, following the dataset's
    evaluation conventions.
-   **Summary quality:** rubric-based evaluation against human ratings,
    including factual consistency, coverage, clarity, and concision.
-   **Action-item quality:** precision/recall or rubric-based checks for
    task accuracy, owner attribution, deadline accuracy, and evidence
    support.
-   **Operational metrics:** processing time per audio minute, stage
    durations, memory use, and failure rate.

If using an LLM-as-judge: - Define the rubric before evaluating. -
Calibrate it against human-rated examples. - Keep judge model and prompt
versions recorded. - Do not present LLM-judge scores as objective ground
truth.

### Required evaluation report

Include: - Dataset/sample description. - Model names and settings. -
Number of recordings and duration evaluated. - WER and DER where valid
reference annotations exist. - Summary/action-item rubric and scores. -
Failure cases and limitations. - Hardware and runtime details. - Clear
separation between smoke tests and formal evaluation.

## 11. User interface requirements

Create a polished, practical application with a distinct visual
identity. Do not copy the beige/burgundy palette of Project 1 or the
teal palette of Project 2.

Suggested identity: warm slate / soft neutral surfaces with a restrained
amber or copper accent, strong charcoal text, and clear status colors.
The design must prioritize legibility over decoration.

Main screens: 1. **Home / Upload:** product explanation, upload area,
supported formats, recent meetings. 2. **Processing:** stage progress,
elapsed time, current stage, error/retry details. 3. **Meeting
Results:** summary, decisions, action items, open questions, concerns.
4. **Transcript:** timestamped speaker turns, search, correction
controls, evidence navigation. 5. **Evaluation:** dataset/sample
details, metrics, run history, limitations. 6. **Settings:** model
choices, local storage path, processing limits, privacy controls.

Keep navigation consistent and visible. Do not hide the app header or
sidebar controls with CSS.

## 12. API requirements (if FastAPI is implemented)

Potential endpoints: - `POST /meetings` --- create a processing job and
upload audio. - `GET /meetings` --- list meeting jobs. -
`GET /meetings/{meeting_id}` --- retrieve job status and metadata. -
`GET /meetings/{meeting_id}/transcript` --- retrieve transcript. -
`GET /meetings/{meeting_id}/analysis` --- retrieve structured
analysis. - `POST /meetings/{meeting_id}/retry` --- retry a failed stage
where supported. - `DELETE /meetings/{meeting_id}` --- delete local
meeting data. - `GET /health` --- health check.

Document request/response schemas and error codes. Avoid duplicating
business logic between API and UI.

## 13. Testing requirements

-   Unit tests for audio validation, schema validation, evidence
    references, and output normalization.
-   Tests for malformed LLM output and missing fields.
-   Tests for unknown speakers and uncertain attribution.
-   Tests for missing deadlines and unassigned tasks.
-   Integration test using a short licensed/sample recording.
-   Pipeline test where diarization fails but transcript remains
    available.
-   Export tests for Markdown, JSON, and text.
-   UI smoke test for upload, processing status, results, and
    navigation.
-   No test should require downloading the full AMI dataset.

## 14. Risks and mitigations

  -----------------------------------------------------------------------
  Risk                                Mitigation
  ----------------------------------- -----------------------------------
  CPU processing is slow              Small model defaults, chunking,
                                      progress reporting, configurable
                                      models

  Speaker overlap reduces accuracy    Mark uncertainty and document
                                      limitations

  Diarization dependency is difficult Evaluate alternatives before
  to install                          committing; isolate behind an
                                      adapter

  LLM invents tasks or owners         Evidence-grounded schema,
                                      conservative prompts, validation

  Long recordings exhaust memory      Streaming/chunked processing and
                                      bounded concurrency

  Dataset access/licensing            Verify terms and begin with a small
  constraints                         authorized sample

  Transcription errors affect         Show transcript confidence/quality
  summaries                           warnings and preserve evidence
  -----------------------------------------------------------------------

## 15. Acceptance criteria

The MVP is complete when: 1. A user can upload a supported audio file.
2. The application validates it and displays useful metadata. 3. The
system produces a timestamped transcript. 4. The system produces speaker
labels or explicitly reports diarization uncertainty. 5. The system
generates a structured summary, decisions, open questions, and action
items. 6. Action items do not receive invented owners or deadlines. 7.
Generated insights link to valid transcript evidence. 8. The user can
review and edit speaker labels and generated notes. 9. The user can
export Markdown, JSON, and transcript text. 10. Results persist locally
and can be reopened. 11. Automated tests pass. 12. The README explains
installation, model setup, dataset access, evaluation, limitations, and
commands. 13. The app has been tested in both empty and completed
states. 14. No claim of formal WER/DER performance is made without a
documented reference evaluation.

## 16. Delivery milestones

1.  Repository inspection and environment preflight.
2.  Working audio upload and metadata validation.
3.  Local transcription with timestamps.
4.  Speaker diarization and alignment.
5.  Structured LLM analysis and evidence references.
6.  Streamlit results, transcript review, and exports.
7.  Persistence, error handling, and tests.
8.  AMI sample evaluation and report.
9.  Documentation and portfolio packaging.

Build the recorded-audio MVP first. Real-time chunked streaming and TTS
summaries are optional later milestones after the batch pipeline is
reliable.
