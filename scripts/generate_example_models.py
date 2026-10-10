"""Generates a few small example .pt files into models_under_test/ so the viewer has
something to pick from. Two are trained on real sklearn datasets (with a metadata
sidecar for nice labels/presets); the third is a bare, untrained state_dict with no
sidecar at all, to prove the generic loader works on a plain weights file too.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_iris, load_wine

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "models_under_test"
OUT_DIR.mkdir(exist_ok=True)


def build_mlp(sizes: list[int]) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def train_classifier(name: str, sizes: list[int], data, epochs=400, lr=0.05):
    X = data.data.astype(np.float32)
    y = data.target.astype(np.int64)
    class_names = list(data.target_names)

    feature_mean = X.mean(axis=0)
    feature_std = X.std(axis=0)
    Xn = (X - feature_mean) / feature_std

    model = build_mlp(sizes)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    X_t = torch.tensor(Xn, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        opt.step()
    model.eval()

    with torch.no_grad():
        acc = (model(X_t).argmax(dim=1) == y_t).float().mean().item()
    print(f"{name}: trained {sizes}, accuracy {acc:.3f}")

    torch.save(model.state_dict(), OUT_DIR / f"{name}.pt")

    metadata = {
        "feature_names": list(data.feature_names),
        "feature_min": X.min(axis=0).tolist(),
        "feature_max": X.max(axis=0).tolist(),
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist(),
        "class_names": class_names,
        "class_means": [X[y == c].mean(axis=0).tolist() for c in range(len(class_names))],
    }
    (OUT_DIR / f"{name}.json").write_text(json.dumps(metadata, indent=2))


def make_untrained_toy(name: str, sizes: list[int]):
    """No training, no metadata sidecar -- exercises the fully generic fallback path
    (no standardization, generic input/output labels, no prediction panel)."""
    model = build_mlp(sizes)
    torch.save(model.state_dict(), OUT_DIR / f"{name}.pt")
    print(f"{name}: untrained {sizes}, no metadata sidecar")


if __name__ == "__main__":
    train_classifier("iris_mlp", [4, 8, 8, 8, 3], load_iris())
    train_classifier("wine_mlp", [13, 16, 12, 3], load_wine())
    make_untrained_toy("toy_untrained", [3, 6, 5, 2])
    print(f"\nwrote models to {OUT_DIR}")
    print(sorted(p.name for p in OUT_DIR.iterdir()))
