# ConversationIntelligence
A local, privacy-first meeting transcription and analysis tool. Upload an audio recording and get a full transcript with speaker labels, an AI-generated summary, decisions, action items, risks, and open questions. In local and self-hosted deployments, processing stays on your own machine or server.

## Table of Contents

1. [Features](#1-features)
2. [Screenshots](#2-screenshots)
3. [How It Works](#3-how-it-works)
4. [Requirements](#4-requirements)
5. [Installation](#5-installation)
6. [Configuration](#6-configuration)
7. [Quick Start](#7-quick-start)
8. [Deployment Options](#8-deployment-options)
9. [Pipeline Stages](#9-pipeline-stages)
10. [Models](#10-models)
11. [Project Structure](#11-project-structure)
12. [Running Tests](#12-running-tests)
13. [Evaluation](#13-evaluation)
14. [Known Limitations](#14-known-limitations)
15. [Privacy & Security](#15-privacy--security)
16. [License](#16-license)
17. [AMI Meeting Corpus](#17-ami-meeting-corpus)

---

## 1. Features

- **Local speech-to-text** via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — no API key required
- **CPU-only speaker diarization** using MFCC features and agglomerative clustering (no pyannote, no credentials)
- **LLM analysis** via [Ollama](https://ollama.com) — runs the model locally; default is `llama3.2:3b`
- **Structured output**: executive summary, topic list, decisions, action items, risks, open questions
- **Evidence linking**: every extracted item is linked back to the transcript segment it came from
- **Four export formats**: Markdown, JSON, plain text, CSV (action items)
- **WER and DER evaluation** with optional reference transcript
- **Speaker renaming** — rename `Speaker 1`, `Speaker 2`, etc. to real names after the fact
- **SQLite persistence** — meetings survive app restarts
- **Streamlit UI** — runs in a browser tab at `localhost:8520`
- Supports `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac` up to 500 MB

---

## 2. Screenshots

| Home — upload a recording | Results — AI analysis |
|---|---|
| Upload zone, recent meetings sidebar | Executive summary, decisions, action items |

| Transcript — speaker turns | Evaluation — WER / DER |
|---|---|
| Per-speaker colour-coded turns, search | Segment count, word count, processing time |

---

## 3. How It Works

```
Audio file
    │
    ▼
 1. Validate        — file type, size, duration checks
 2. Copy            — save original to data/meetings/<id>/
 3. Preprocess      — resample to 16 kHz mono WAV (librosa)
 4. Transcribe      — faster-whisper → timestamped segments
 5. Diarize         — MFCC + agglomerative clustering → speaker labels
 6. Align           — merge transcript segments with speaker segments
 7. Analyse         — Ollama LLM → structured JSON (summary, decisions, …)
 8. Validate output — evidence cross-check, schema validation
    │
    ▼
 SQLite + filesystem storage
```

The pipeline runs in a background thread so the Streamlit UI stays responsive.

---

## 4. Requirements

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11 or 3.12 | 3.14 also works |
| [Ollama](https://ollama.com/download) | 0.6+ | Must be running before analysis |
| ffmpeg | any recent | Optional; improves MP3/M4A support |
| RAM | ≥ 8 GB | 16 GB recommended for `medium` Whisper model |
| Disk | ≥ 2 GB free | For Whisper model files |

**No GPU required.** Everything runs on CPU.

---

## 5. Installation

### 5.1 Install Ollama

Download and install from [https://ollama.com/download](https://ollama.com/download).

Pull the default LLM:

```powershell
ollama pull llama3.2:3b
```

Verify Ollama is running:

```powershell
ollama list
```

### 5.2 Install Python

Download Python 3.12 from [https://www.python.org/downloads/](https://www.python.org/downloads/).

Tick **"Add Python to PATH"** during setup.

### 5.3 Install ffmpeg (optional but recommended)

```powershell
winget install Gyan.FFmpeg
```

Or download from [https://ffmpeg.org/download.html](https://ffmpeg.org/download.html) and add `ffmpeg.exe` to your PATH.

### 5.4 Clone the repository

```powershell
git clone https://github.com/emanadan418-stack/ConversationIntelligence.git
cd ConversationIntelligence
```

### 5.5 Create a virtual environment and install dependencies

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** `faster-whisper` will download the Whisper model on first use (about 150 MB for `base`, 1.5 GB for `medium`). This is stored in `~/.cache/huggingface/`.

### 5.6 Create your environment file

```powershell
Copy-Item .env.example .env
```

Edit `.env` to set your preferred model names, storage path, or file size limits (all defaults work out of the box).

---

## 6. Configuration

All settings are read from `.env` at startup. See `.env.example` for the full list.

| Variable | Default | Description |
|---|---|---|
| `DATA_DIR` | `./data` | Where meetings, transcripts, and the database are stored |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Model used for analysis |
| `WHISPER_MODEL` | `base` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `MAX_FILE_SIZE_MB` | `500` | Upload size limit |
| `MAX_DURATION_SECONDS` | `7200` | Recording duration limit (2 hours) |
| `MAX_SPEAKERS` | `6` | Upper bound on speaker count for diarization |
| `DEBUG` | `false` | Enable verbose logging |

---

## 7. Quick Start

```powershell
# 1. Activate your virtual environment
.\venv\Scripts\Activate.ps1

# 2. Start Ollama (if not already running as a service)
Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden

# 3. Launch the app
streamlit run app.py --server.port 8520
```

Open [http://localhost:8520](http://localhost:8520) in your browser.

**To process a meeting:**
1. Click **New Meeting** (or drag a file onto the upload zone on the Home page).
2. Wait for the pipeline to complete — progress is shown in the sidebar.
3. Click the meeting in the sidebar to open the Results page.

---

## 8. Deployment Options

### 8.1 Local (recommended for full functionality)

The only deployment that gives you all features — Ollama LLM analysis, persistent storage, and no memory limits:

```powershell
streamlit run app.py --server.port 8520
```

### 8.2 Docker (self-hosted server)

The recommended path for running on a VM or home server. Ollama must run on the host or a reachable address.

```bash
# Build
docker build -t conversation-intelligence .

# Run — mount volumes for persistent data and cached Whisper models
docker run -p 8520:8520 \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  -v $(pwd)/data:/app/data \
  -v whisper-cache:/app/cache/huggingface \
  conversation-intelligence
```

> **Linux Docker:** `host.docker.internal` is not set automatically. Add `--add-host=host.docker.internal:host-gateway` to the `docker run` command, or set `OLLAMA_HOST` to the host's LAN IP (e.g. `http://192.168.1.x:11434`).

**Volume details:**

| Volume path | Contents | Why persistent |
|---|---|---|
| `/app/data` | SQLite DB, audio files, transcripts | Lost without it on container restart |
| `/app/cache/huggingface` | Whisper model files (~145 MB–3 GB) | Avoids re-downloading on every restart |

### 8.3 Streamlit Community Cloud — honest limitations

You can deploy to [Streamlit Community Cloud](https://streamlit.io/cloud) for free, but expect these constraints:

| Capability | Local | Streamlit Cloud |
|---|---|---|
| Speech-to-text | ✅ Full | ✅ Works (slow on free tier) |
| Speaker diarization | ✅ Full | ✅ Works |
| LLM analysis | ✅ Ollama | ⚠️ **Falls back to pattern matching** — Ollama is not available |
| Data persistence | ✅ SQLite on disk | ❌ Ephemeral — lost on each restart |
| RAM | ≥ 8 GB recommended | 1 GB free tier (may OOM on `small`+ Whisper model) |
| Whisper model download | Once, cached | On every cold start (~145 MB for `base`) |

**Verdict:** Streamlit Community Cloud is suitable for demos but not for real meeting analysis. Use local or Docker for production use.

---

## 9. Pipeline Stages


| Stage | Module | What happens |
|---|---|---|
| Validate | `src/audio_ingestion.py` | Checks file type, size, and minimum duration |
| Copy | `src/pipeline.py` | Saves the original file to `data/meetings/<id>/original.*` |
| Preprocess | `src/pipeline.py` | Resamples to 16 kHz mono WAV using librosa |
| Transcribe | `src/transcription.py` | faster-whisper produces timestamped segments |
| Diarize | `src/diarization.py` | MFCC extraction → StandardScaler → AgglomerativeClustering (Ward) |
| Align | `src/alignment.py` | Merges transcript and diarization timelines by time overlap |
| Analyse | `src/analysis.py` | Sends chunked transcript to Ollama; extracts JSON with retry |
| Validate output | `src/evidence.py` | Confirms every evidence reference points to a real segment ID |

Diarization uses a silhouette-score sweep to estimate speaker count automatically (up to `MAX_SPEAKERS`). For long recordings the hop length is scaled to cap frame count at 4000, preventing out-of-memory errors.

---

## 10. Models

### Speech-to-Text (Whisper)

| Model | Size | Speed (CPU) | Accuracy |
|---|---|---|---|
| `tiny` | ~75 MB | fastest | lowest |
| `base` | ~145 MB | fast | good (default) |
| `small` | ~460 MB | moderate | better |
| `medium` | ~1.5 GB | slow | best practical |
| `large-v3` | ~3 GB | slowest | highest |

Change the model in Settings or by setting `WHISPER_MODEL` in `.env`.

### LLM (Ollama)

Default: `llama3.2:3b`. Any chat model available in your local Ollama installation works. Larger models produce more detailed analysis at the cost of speed.

```powershell
# Examples
ollama pull llama3.2:3b       # default, fast
ollama pull llama3.1:8b       # better quality
ollama pull mistral:7b        # alternative
```

---

## 11. Project Structure

```
ConversationIntelligence/
├── app.py                  # Streamlit UI (all pages)
├── src/
│   ├── schemas.py              # Pydantic v2 data models
│   ├── pipeline.py             # 8-stage processing coordinator
│   ├── transcription.py        # faster-whisper STT
│   ├── audio_preprocessing.py  # Resampling and format conversion
│   ├── diarization.py          # MFCC-based speaker clustering
│   ├── alignment.py            # Transcript + diarization merge
│   ├── analysis.py             # Ollama LLM structured analysis
│   ├── storage.py              # SQLite + filesystem persistence
│   ├── audio_ingestion.py      # File validation helpers
│   ├── export.py               # MD / JSON / TXT / CSV export
│   ├── evaluation.py           # WER, DER, transcript statistics
│   └── evidence.py             # Evidence reference validation
├── tests/
│   ├── conftest.py             # Shared pytest fixtures (synthetic audio)
│   ├── test_schemas.py         # Pydantic schema validation
│   ├── test_pipeline.py        # Pipeline stages, alignment, speaker renaming
│   ├── test_analysis.py        # LLM JSON extraction, rule-based fallback
│   ├── test_audio.py           # Audio validation and preprocessing
│   ├── test_evidence.py        # Evidence reference validation
│   ├── test_export.py          # Markdown, JSON, CSV export
│   ├── test_compat_bugs.py     # av monkey-patch, long-audio memory guards
│   └── test_thread_safety.py   # Thread-safe status callback
├── .streamlit/
│   └── config.toml             # Streamlit theme and upload size
├── .env.example                # Environment variable template
├── requirements.txt            # Runtime Python dependencies
├── requirements-dev.txt        # Testing dependencies (includes requirements.txt)
├── packages.txt                # System packages for Streamlit Community Cloud
├── runtime.txt                 # Python version for Streamlit Community Cloud
├── Dockerfile                  # Container build for self-hosted deployment
├── .dockerignore               # Excludes data, venv, secrets from Docker image
└── data/                       # Created at runtime — excluded from git
    ├── conversations.db    # SQLite database
    └── meetings/           # Per-meeting audio, transcripts, analyses
```

---

## 12. Running Tests

```powershell
# Install test dependencies
pip install -r requirements-dev.txt

# Run the full test suite
pytest

# With verbose output
pytest -v

# A specific module
pytest tests/test_analysis.py -v
```

**Result: 91 tests pass.**

Tests cover Pydantic schemas, pipeline stages (alignment, speaker renaming), LLM analysis (JSON extraction, rule-based fallback), audio validation and preprocessing, evidence reference validation, export formats (Markdown, JSON, CSV), the `av` compatibility patch, and thread safety of the status callback.

> Tests do **not** require Ollama or a GPU. All external calls are mocked. Test audio is generated synthetically — no real recordings are required.

---

## 13. Evaluation

The Evaluation page (accessible from the Results page) reports:

| Metric | Description |
|---|---|
| Segment count | Number of transcript segments |
| Word count | Total words transcribed |
| Speaker count | Number of distinct speakers detected |
| Processing time | Per-stage breakdown (transcription, diarization, analysis) |
| WER | Word Error Rate — only if you paste a reference transcript |
| DER | Diarization Error Rate — only if you paste a reference diarization |

WER is computed with [jiwer](https://github.com/jitsi/jiwer). DER uses a simple overlap-based calculation.

---

## 14. Known Limitations

- **No real-time transcription** — file upload only.
- **CPU-only** — transcription and diarization are slower than GPU-based tools. A 30-minute meeting takes roughly 3–8 minutes on a modern CPU with the `base` model.
- **Speaker diarization accuracy** — MFCC + clustering is less accurate than neural diarization (pyannote). It works well for 2–4 clearly distinct speakers but may struggle with similar voices or high noise.
- **LLM analysis quality** — depends on the Ollama model. `llama3.2:3b` is fast but can miss nuance. Use a larger model for critical meetings.
- **No multi-channel audio** — stereo files are mixed to mono before processing.
- **Language** — Whisper supports 99 languages, but analysis prompts are in English.
- **Maximum file duration** — configurable via `MAX_DURATION_SECONDS`; default 2 hours.


## 15. Privacy & Security

- **Local and self-hosted processing:** Audio, transcripts, and analysis are processed on your own machine or server.
- **Ollama runs locally:** The LLM is served by your local Ollama installation, not a cloud API.
- **Streamlit Community Cloud:** Uploaded data is processed on Streamlit's hosted infrastructure. Do not upload confidential recordings there.
- **Data directory is excluded from git** (see `.gitignore`). Your meeting recordings and transcripts are not included in the source repository.
- **No authentication:** The app is intended for local single-user use. Do not expose port 8520 to the internet.

---


## 16. License

MIT License — see [LICENSE](LICENSE).

---

## 17. AMI Meeting Corpus

This project recommends the **AMI Meeting Corpus** as the principal dataset for formal evaluation of transcription quality (WER) and speaker diarization (DER).

**What the AMI corpus is:**
The AMI corpus contains approximately 100 hours of meeting recordings made in controlled conditions, with professional annotations for transcription, speaker turns, topics, and meeting summaries. The scenario meetings (ES-series) used participants in scripted roles — such as a product-design team creating a remote control — specifically to support speech and NLP research.

**Official source and citation:**

> Carletta, J., Ashby, S., Bourban, S., Flynn, M., Guillemot, M., Hain, T., Kilgour, J., Macherey, K., Macherey, W., Noth, E., Paci, F., Renals, S., Riedhammer, K., Seidl, T., Stüker, S., Tüske, M., & Waibel, A. (2005). *The AMI Meeting Corpus: A Pre-Announcement.* In S. Renals & S. Bengio (Eds.), Machine Learning for Multimodal Interaction (MLMI 2005), Lecture Notes in Computer Science, vol. 3869. Springer, Berlin, Heidelberg.

Corpus access: [https://groups.inf.ed.ac.uk/ami/corpus/](https://groups.inf.ed.ac.uk/ami/corpus/)
License: Creative Commons Attribution 4.0 International (CC BY 4.0) — free for research and commercial use with attribution.

**Data bundled with this repository:**

**None.** No AMI recordings, reference transcripts, speaker annotations, or derived outputs are included in this repository.

The `data/` directory, which stores uploaded recordings and all pipeline outputs (transcripts, analyses, the SQLite database), is listed in `.gitignore` and is never committed. During development, meeting ES2008a (Mix-Headset channel) was uploaded manually through the application's upload interface for end-to-end pipeline testing. That local copy is not part of the source tree.

To evaluate this application against the AMI corpus:
1. Download a recording and its reference transcript from the corpus distribution page above.
2. Upload the recording through the app's Home page.
3. Paste the reference transcript in the Evaluation page to compute WER.

---

**Built with:** [Streamlit](https://streamlit.io) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [Ollama](https://ollama.com) · [librosa](https://librosa.org) · [scikit-learn](https://scikit-learn.org) · [SQLAlchemy](https://www.sqlalchemy.org) · [Pydantic](https://docs.pydantic.dev)
