# dnn-surgeon

A local web inspector for deep neural network checkpoints: browse safetensors
weights, trace live forward passes, and view model architectures through
portable **Archview** packages.

## Layout

```
src/backend/    FastAPI server (checkpoint readers, live tracer, archview loader)
src/frontend/   Static UI (HTML/CSS/JS, vendored KaTeX and three.js)
archviews/      Portable per-model architecture packages (see docs/archview.md)
scripts/        Launchers and browser verification scripts
tests/          Python test suite
docs/           Documentation
```

Model checkpoints go in `models_under_test/` (git-ignored).

## Setup

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Run

```bash
scripts\start_server.bat     # starts the server and opens the browser
scripts\runserver.bat        # server only
```

The inspector is served at http://127.0.0.1:8000/.

## Test

```bash
.venv\Scripts\python -m pytest tests
```
