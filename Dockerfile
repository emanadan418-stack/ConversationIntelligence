FROM python:3.12-slim

# System packages: libsndfile1 for soundfile, ffmpeg for MP3/M4A support
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies before copying source (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

# ── Paths ────────────────────────────────────────────────────────────────────
# Whisper model cache — mount a volume here to avoid re-downloading on restart
ENV HF_HOME=/app/cache/huggingface

# Meeting data (audio, transcripts, DB) — always mount a volume here
ENV DATA_DIR=/app/data

# ── Ollama ───────────────────────────────────────────────────────────────────
# Ollama must run externally. Set OLLAMA_HOST to reach it.
#
# Docker Desktop (Mac/Windows): host.docker.internal works out of the box.
# Linux Docker: add --add-host=host.docker.internal:host-gateway to docker run,
#               or set OLLAMA_HOST to the host's LAN IP (e.g. http://192.168.1.x:11434).
ENV OLLAMA_HOST=http://host.docker.internal:11434
ENV OLLAMA_MODEL=llama3.2:3b

# Whisper model size — tiny/base/small/medium (base ≈ 145 MB, downloads on first use)
ENV WHISPER_MODEL=base

EXPOSE 8520

CMD ["streamlit", "run", "app.py", "--server.port=8520", "--server.address=0.0.0.0"]
