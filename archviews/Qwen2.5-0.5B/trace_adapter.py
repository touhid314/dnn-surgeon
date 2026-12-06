"""Run a local Qwen2 forward pass one real decoder block at a time."""

from __future__ import annotations

import os
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import torch
from fastapi import HTTPException


MAX_TOKENS = 256
MAX_GENERATED_TOKENS = 8
MAX_SESSIONS = 2


@dataclass
class Stage:
    metadata: dict
    values: torch.Tensor  # CPU, two-dimensional: token rows x feature columns.


@dataclass
class Cycle:
    token_ids: list[int]
    generated_id: int | None = None
    stages: list[Stage] = field(default_factory=list)
    hidden: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    position_ids: torch.Tensor | None = None
    cache_position: torch.Tensor | None = None
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None
    predictions: list[dict] = field(default_factory=list)


@dataclass
class TraceSession:
    id: str
    file: str
    cycles: list[Cycle]
    last_access: float = field(default_factory=time.monotonic)


class LiveTracer:
    def __init__(self):
        self.lock = threading.RLock()
        self.model = None
        self.tokenizer = None
        self.create_causal_mask = None
        self.model_path: Path | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sessions: dict[str, TraceSession] = {}

    def _load_model(self, path: Path):
        if self.model_path == path and self.model is not None:
            return
        # The local TensorFlow install is incompatible with NumPy 2; this tracer only needs PyTorch.
        os.environ["USE_TF"] = "0"
        os.environ["USE_FLAX"] = "0"
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.models.qwen2.modeling_qwen2 import create_causal_mask

        if self.model is not None:
            self.sessions.clear()
            self.model = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            str(path.parent), local_files_only=True, dtype=dtype, attn_implementation="eager"
        ).eval().to(self.device)
        if model.config.model_type != "qwen2":
            raise HTTPException(status_code=400, detail="The live tracer supports Qwen2 checkpoints")
        self.tokenizer = AutoTokenizer.from_pretrained(str(path.parent), local_files_only=True, use_fast=True)
        self.model = model
        self.create_causal_mask = create_causal_mask
        self.model_path = path

    def _get_session(self, session_id: str) -> TraceSession:
        session = self.sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Trace session expired or was reset")
        session.last_access = time.monotonic()
        return session

    def _stage(self, cycle: Cycle, name: str, kind: str, tensor: torch.Tensor) -> Stage:
        raw = tensor.detach()
        matrix = raw.squeeze(0)
        if matrix.ndim == 1:
            matrix = matrix.unsqueeze(1)
        values = matrix.to("cpu").contiguous()
        stats = raw.float()
        metadata = {
            "index": len(cycle.stages), "name": name, "kind": kind,
            "shape": list(raw.shape), "matrix_shape": list(values.shape),
            "dtype": str(raw.dtype).removeprefix("torch."),
            "min": float(stats.min().item()), "max": float(stats.max().item()),
            "mean": float(stats.mean().item()),
        }
        return Stage(metadata, values)

    def _new_cycle(self, ids: list[int], generated_id: int | None = None) -> Cycle:
        cycle = Cycle(token_ids=ids.copy(), generated_id=generated_id)
        token_tensor = torch.tensor(ids, dtype=torch.int64).unsqueeze(0)
        cycle.stages.append(self._stage(cycle, "Token IDs", "input", token_tensor))
        return cycle

    def _next_name(self, cycle: Cycle) -> str | None:
        index = len(cycle.stages)
        layers = self.model.config.num_hidden_layers
        if index == 1:
            return "Token embedding"
        if 2 <= index <= layers + 1:
            return f"Layer {index - 1}"
        if index == layers + 2:
            return "Final RMSNorm"
        if index == layers + 3:
            return "LM head / logits"
        return None

    def _serialize(self, session: TraceSession) -> dict:
        cycle = session.cycles[-1]
        return {
            "session_id": session.id,
            "file": session.file,
            "device": str(self.device),
            "total_steps": self.model.config.num_hidden_layers + 3,
            "max_tokens": MAX_TOKENS,
            "max_generated_tokens": MAX_GENERATED_TOKENS,
            "active_cycle": len(session.cycles) - 1,
            "next_name": self._next_name(cycle),
            "done": self._next_name(cycle) is None,
            "cycles": [
                {
                    "index": index,
                    "generated_id": item.generated_id,
                    "tokens": [
                        {"index": position, "id": token_id, "piece": self.tokenizer.convert_ids_to_tokens(token_id)}
                        for position, token_id in enumerate(item.token_ids)
                    ],
                    "decoded_text": self.tokenizer.decode(item.token_ids, skip_special_tokens=False),
                    "stages": [stage.metadata for stage in item.stages],
                    "predictions": item.predictions,
                }
                for index, item in enumerate(session.cycles)
            ],
        }

    def start(self, path: Path, file: str, text: str | None, token_ids: list[int] | None) -> dict:
        with self.lock:
            self._load_model(path)
            if (text is None) == (token_ids is None):
                raise HTTPException(status_code=400, detail="Provide either text or token IDs")
            if text is not None:
                if not text or len(text) > 20_000:
                    raise HTTPException(status_code=400, detail="Enter 1 to 20,000 characters of text")
                ids = self.tokenizer.encode(text, add_special_tokens=False)
            else:
                ids = token_ids or []
                if any(type(value) is not int or value < 0 or value >= self.model.config.vocab_size for value in ids):
                    raise HTTPException(status_code=400, detail="Token IDs must be integers inside the model vocabulary")
            if not ids:
                raise HTTPException(status_code=400, detail="The input produced no tokens")
            if len(ids) > MAX_TOKENS:
                raise HTTPException(status_code=400, detail=f"Input has {len(ids)} tokens; this local tracer supports up to {MAX_TOKENS} without truncation")
            while len(self.sessions) >= MAX_SESSIONS:
                oldest = min(self.sessions.values(), key=lambda item: item.last_access)
                del self.sessions[oldest.id]
            session = TraceSession(uuid4().hex, file, [self._new_cycle(ids)])
            self.sessions[session.id] = session
            return self._serialize(session)

    def step(self, session_id: str) -> dict:
        with self.lock, torch.inference_mode():
            session = self._get_session(session_id)
            cycle = session.cycles[-1]
            index = len(cycle.stages)
            layers = self.model.config.num_hidden_layers
            if index > layers + 3:
                raise HTTPException(status_code=409, detail="This pass is complete; continue with the predicted token or start a new trace")

            if index == 1:
                ids = torch.tensor(cycle.token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
                cycle.hidden = self.model.model.embed_tokens(ids)
                cycle.cache_position = torch.arange(ids.shape[1], device=self.device)
                cycle.position_ids = cycle.cache_position.unsqueeze(0)
                cycle.attention_mask = self.create_causal_mask(
                    config=self.model.config, input_embeds=cycle.hidden, attention_mask=None,
                    cache_position=cycle.cache_position, past_key_values=None, position_ids=cycle.position_ids,
                )
                cycle.position_embeddings = self.model.model.rotary_emb(cycle.hidden, cycle.position_ids)
                output = cycle.hidden
                name, kind = "Token embedding", "embedding"
            elif index <= layers + 1:
                layer_number = index - 1
                block = self.model.model.layers[layer_number - 1]
                cycle.hidden = block(
                    cycle.hidden, attention_mask=cycle.attention_mask, position_ids=cycle.position_ids,
                    past_key_values=None, use_cache=False, cache_position=cycle.cache_position,
                    position_embeddings=cycle.position_embeddings,
                )
                output = cycle.hidden
                name, kind = f"Layer {layer_number}", "layer"
            elif index == layers + 2:
                cycle.hidden = self.model.model.norm(cycle.hidden)
                output = cycle.hidden
                name, kind = "Final RMSNorm", "norm"
            else:
                output = self.model.lm_head(cycle.hidden)
                name, kind = "LM head / logits", "logits"
                probabilities = torch.softmax(output[0, -1].float(), dim=-1)
                top_probs, top_ids = torch.topk(probabilities, 5)
                cycle.predictions = [
                    {"id": int(token_id), "text": self.tokenizer.decode([int(token_id)], skip_special_tokens=False), "probability": float(probability)}
                    for token_id, probability in zip(top_ids.tolist(), top_probs.tolist())
                ]

            cycle.stages.append(self._stage(cycle, name, kind, output))
            if kind == "logits":
                cycle.hidden = cycle.attention_mask = cycle.position_ids = cycle.cache_position = cycle.position_embeddings = None
                del output
            return self._serialize(session)

    def continue_greedy(self, session_id: str) -> dict:
        with self.lock:
            session = self._get_session(session_id)
            cycle = session.cycles[-1]
            if self._next_name(cycle) is not None:
                raise HTTPException(status_code=409, detail="Finish the current pass before continuing")
            if len(session.cycles) - 1 >= MAX_GENERATED_TOKENS:
                raise HTTPException(status_code=400, detail=f"This trace keeps up to {MAX_GENERATED_TOKENS} generated-token passes")
            if len(cycle.token_ids) >= MAX_TOKENS:
                raise HTTPException(status_code=400, detail=f"Cannot add a token beyond the {MAX_TOKENS}-token limit")
            predicted_id = cycle.predictions[0]["id"]
            session.cycles.append(self._new_cycle(cycle.token_ids + [predicted_id], predicted_id))
            return self._serialize(session)

    def status(self, session_id: str) -> dict:
        with self.lock:
            return self._serialize(self._get_session(session_id))

    def reset(self, session_id: str) -> dict:
        with self.lock:
            self._get_session(session_id)
            del self.sessions[session_id]
            return {"reset": True}

    def window(self, session_id: str, cycle_index: int, stage_index: int, row: int, col: int, rows: int, cols: int) -> dict:
        with self.lock:
            session = self._get_session(session_id)
            if cycle_index >= len(session.cycles) or stage_index >= len(session.cycles[cycle_index].stages):
                raise HTTPException(status_code=404, detail="Trace stage not found")
            stage = session.cycles[cycle_index].stages[stage_index]
            total_rows, total_cols = stage.values.shape
            if row >= total_rows or col >= total_cols:
                raise HTTPException(status_code=400, detail="Window starts outside the output matrix")
            patch = stage.values[row:min(row + rows, total_rows), col:min(col + cols, total_cols)]
            numbers = patch.float().tolist() if patch.dtype != torch.int64 else patch.tolist()
            if patch.dtype == torch.bfloat16:
                bits = patch.contiguous().view(torch.uint16).tolist()
                raw = [[struct.pack("<H", value).hex(" ") for value in line] for line in bits]
            elif patch.dtype == torch.float32:
                raw = [[struct.pack("<f", value).hex(" ") for value in line] for line in numbers]
            else:
                raw = [[struct.pack("<q", value).hex(" ") for value in line] for line in numbers]
            labels = []
            if stage.metadata["kind"] == "logits":
                labels = [self.tokenizer.decode([index], skip_special_tokens=False) for index in range(col, col + len(numbers[0]))]
            return {
                "row": row, "col": col, "cells": [
                    [{"value": repr(value), "hex": raw[i][j]} for j, value in enumerate(line)]
                    for i, line in enumerate(numbers)
                ],
                "column_labels": labels,
            }


tracer = LiveTracer()
