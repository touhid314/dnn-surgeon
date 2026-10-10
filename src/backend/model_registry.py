"""Tracks which model file (from models_under_test/) is currently active. Switching
models re-runs the full generic loader; a failed load leaves the previous model active
rather than leaving the app in a broken state.
"""
from __future__ import annotations

from pathlib import Path

from dynamic_model import LoadedModel, ModelLoadError

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models_under_test"


class ModelRegistry:
    def __init__(self):
        self.active_name: str | None = None
        self.active: LoadedModel | None = None

    def list_models(self) -> list[str]:
        if not MODELS_DIR.exists():
            return []
        names = {p.stem for p in MODELS_DIR.glob("*.pt")} | {p.stem for p in MODELS_DIR.glob("*.pth")}
        return sorted(names)

    def _resolve(self, name: str) -> Path:
        for ext in (".pt", ".pth"):
            p = MODELS_DIR / f"{name}{ext}"
            if p.exists():
                return p
        raise ModelLoadError(f"no model file named '{name}' in {MODELS_DIR}")

    def select(self, name: str) -> LoadedModel:
        path = self._resolve(name)
        loaded = LoadedModel(path)  # raises before we touch self.active on failure
        self.active = loaded
        self.active_name = name
        return loaded

    def ensure_default(self):
        if self.active is not None:
            return
        names = self.list_models()
        if names:
            self.select(names[0])


_registry = ModelRegistry()


def get_registry() -> ModelRegistry:
    return _registry
