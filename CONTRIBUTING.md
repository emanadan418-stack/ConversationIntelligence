# Contributing

Thank you for your interest in contributing to ConversationIntelligence.

## Ground rules

- **Preserve the local-first, no-credentials design.** All processing must remain on the user's machine. Do not add integrations that send audio, transcripts, or analysis to external servers.
- **Keep the CPU-only requirement.** The diarization and transcription pipeline must work without a GPU.
- **Do not break existing tests.** Run `pytest` before submitting a pull request.
- **Do not commit secrets or user data.** The `data/` directory and `.env` are excluded from git for a reason.

## Development setup

```powershell
git clone https://github.com/YOUR_USERNAME/ConversationIntelligence.git
cd ConversationIntelligence
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running tests

```powershell
pytest -v
```

91 tests must pass. Tests do not require Ollama or a real audio file — all external calls are mocked.

## Submitting changes

1. Fork the repository and create a branch from `main`.
2. Make your changes and add or update tests as needed.
3. Run `pytest` and confirm all tests pass.
4. Open a pull request with a clear description of what changed and why.

## Reporting issues

Please open a GitHub issue with:
- Your OS and Python version
- The exact error message or unexpected behaviour
- Steps to reproduce
