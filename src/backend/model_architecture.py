"""Inspect saved tensor structure without loading model weights."""
from __future__ import annotations
import json
import re
from pathlib import Path
from fastapi import HTTPException
from safetensor_inspector import read_manifest, available_files, resolve_file
from model_implementation import inspect_implementation

def inspect_architecture(path: Path) -> dict:
    config_path = path.parent / "config.json"
    config = {}
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="The model config is not valid JSON") from exc
    # An index declares which shards belong to one checkpoint. Otherwise inspect
    # only the chosen file; neighboring checkpoints may be unrelated.
    paths = [path]
    for index in path.parent.glob("*.safetensors.index.json"):
        try:
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            names = set(mapping.values())
            if path.name in names:
                paths = [(path.parent / name).resolve() for name in sorted(names)]
                if any(p.parent != path.parent.resolve() or not p.is_file() for p in paths):
                    raise HTTPException(status_code=400, detail="Checkpoint index references missing or invalid shards")
                break
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid checkpoint shard index") from exc
    known = {resolve_file(f["path"]): f["path"] for f in available_files()}
    groups = {}
    tensors = []
    for shard in paths:
        for t in read_manifest(shard)["tensors"]:
            tensor = {k: t[k] for k in ("name", "shape", "dtype", "elements")}
            tensor["file"] = known.get(shard, shard.relative_to(path.parent).as_posix())
            tensors.append(tensor)
            match = re.match(r"^(.*?\.(?:layers|blocks|h)\.\d+)(?:\.|$)", t["name"])
            group = match.group(1) if match else t["name"].rsplit(".", 1)[0]
            groups.setdefault(group, []).append(tensor)
    def natural(value):
        return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", value)]
    components = []
    for name in sorted(groups, key=natural):
        ts = groups[name]
        kind = "saved module"
        if any("linear_attn" in t["name"] for t in ts): kind = "Linear attention + MLP"
        elif any("self_attn" in t["name"] for t in ts): kind = "Self-attention + MLP"
        elif ".visual.blocks." in name: kind = "Vision transformer block"
        components.append({"name": name, "kind": kind, "tensors": ts, "elements": sum(t["elements"] for t in ts)})
    return {"model_name": path.parent.name, "file": path.name, "config": config,
            "tensors": tensors, "components": components,
            "elements": sum(t["elements"] for t in tensors), "shards": len(paths),
            "execution": None, "implementation": inspect_implementation(path.parent, config)}
