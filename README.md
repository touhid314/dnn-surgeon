<div align="center">

# 🩺 dnn-surgeon

**Open up a neural network checkpoint and see what's inside.**

A local, browser-based inspector for deep neural networks: explore architectures,
browse weights, and trace live forward passes, straight from `.safetensors` files.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-5.x-FFD21E)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Model view](docs/images/model-view.png)

</div>

## ✨ Features

- **Architecture view**: an interactive, zoomable diagram of the model's forward flow,
  with tensor shapes on every edge, identity skips and residual additions
- **Block inspector**: click any block to see its math (rendered with KaTeX), its weights
  and its source, then drill down to individual neurons
- **Safetensors explorer**: browse every tensor in a checkpoint and read exact values
  without loading whole tensors into memory
- **Live inference tracer**: run staged inference through a model and follow it step by step
- **Weight terrain**: render a tensor region as an interactive 3D surface (three.js)
- **Portable Archviews**: per-model architecture packages that live outside the app code,
  and can be imported, exported and shared ([spec](docs/archview.md))

Ships with Archviews for **Qwen2.5-0.5B**, **Qwen3.5-0.8B** and **GLM-4-9B-0414**.

## 🚀 Quick start

```bash
git clone https://github.com/touhid314/dnn-surgeon.git
cd dnn-surgeon
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
scripts\start_server.bat
```

Then open **http://127.0.0.1:8000/**. To start only the server, run
`scripts\runserver.bat` (or `scripts\run.ps1`).

### Adding models

Put a Hugging Face model folder (`config.json` and `*.safetensors`) in `models_under_test/`,
or open any local path or upload files from the **Model library** page. Checkpoints are
git-ignored.

## 🗂️ Project structure

```
dnn-surgeon/
├── src/
│   ├── backend/     FastAPI server: checkpoint readers, live tracer, Archview loader
│   └── frontend/    Static UI (vanilla JS, vendored KaTeX and three.js)
├── archviews/       Portable per-model architecture packages
├── scripts/         Launchers and Playwright browser checks
├── tests/           Test suite
└── docs/            Archview spec and images
```

## 🧪 Testing

```bash
.venv\Scripts\python -m pytest tests
```

The browser checks in `scripts/verify_*_browser.py` need a running server and Playwright.

## 📄 License

[MIT](LICENSE) © Touhidul Islam. Vendored KaTeX and three.js keep their own MIT licenses.
