"""Generic loader: takes any .pt/.pth file -- a raw state_dict or a full pickled
nn.Module -- and reconstructs it as a plain left-to-right sequence of Linear+activation
layers via torch.fx, so the viewer never hardcodes an architecture.

Only simple feedforward chains are supported for now: no branching/skip connections,
no conv/batchnorm/attention. Anything else surfaces as a clear ModelLoadError rather
than silently guessing wrong -- the ResNet-scale work this replaces is archived in
src/backend_resnet_archive/ for when this viewer is extended to handle it.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.fx as fx
import torch.nn as nn

ACTIVATION_CLASSES = {
    "ReLU": "relu",
    "Sigmoid": "sigmoid",
    "Tanh": "tanh",
    "LeakyReLU": "leaky_relu",
    "GELU": "gelu",
    "ELU": "elu",
    "SiLU": "silu",
    "Softmax": "softmax",
}


class ModelLoadError(Exception):
    pass


def _state_dict_to_module(state_dict: dict) -> nn.Module:
    """Infer a plain Linear-only nn.Sequential from a raw state_dict. A weights-only
    file records no activation functions, so this assumes ReLU between layers."""
    groups: dict[str, dict] = {}
    order: list[str] = []
    for key, tensor in state_dict.items():
        if not (key.endswith(".weight") or key.endswith(".bias")):
            continue
        prefix = key.rsplit(".", 1)[0]
        if prefix not in groups:
            groups[prefix] = {}
            order.append(prefix)
        groups[prefix]["weight" if key.endswith(".weight") else "bias"] = tensor

    layers = []
    for prefix in order:
        w = groups[prefix].get("weight")
        b = groups[prefix].get("bias")
        if w is None or w.dim() != 2:
            shape = tuple(w.shape) if w is not None else None
            raise ModelLoadError(
                f"'{prefix}' has a non-Linear shape ({shape}) -- only plain Linear-layer "
                "state_dicts are supported right now."
            )
        layers.append((w, b))

    if not layers:
        raise ModelLoadError("no Linear-shaped (2D weight + 1D bias) tensors found in this file.")

    modules = []
    for i, (w, b) in enumerate(layers):
        out_f, in_f = w.shape
        lin = nn.Linear(in_f, out_f, bias=b is not None)
        with torch.no_grad():
            lin.weight.copy_(w)
            if b is not None:
                lin.bias.copy_(b)
        modules.append(lin)
        if i < len(layers) - 1:
            modules.append(nn.ReLU())
    return nn.Sequential(*modules)


class CapturingInterpreter(fx.Interpreter):
    def __init__(self, gm):
        super().__init__(gm)
        self.outputs: dict[str, torch.Tensor] = {}

    def run_node(self, n):
        result = super().run_node(n)
        if isinstance(result, torch.Tensor):
            self.outputs[n.name] = result.detach()
        return result


class LoadedModel:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.metadata = self._load_metadata()

        obj = self._torch_load()
        if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
            obj = obj["state_dict"]  # common checkpoint wrapper format
        module = obj if isinstance(obj, nn.Module) else _state_dict_to_module(obj)
        module.eval()
        self.module = module

        try:
            self.traced = fx.symbolic_trace(module)
        except Exception as e:
            raise ModelLoadError(f"could not trace this model's forward pass: {e}") from e

        self.nodes: list[fx.Node] = [n for n in self.traced.graph.nodes if n.op != "output"]
        self._check_supported()
        self._build_layers()

    def _torch_load(self):
        try:
            return torch.load(self.path, map_location="cpu", weights_only=True)
        except Exception:
            # weights_only rejects pickled nn.Module objects (only allows tensor-like
            # data). Falling back to a full unpickle is only safe because these are
            # files the user placed in models_under_test/ themselves, not arbitrary
            # untrusted downloads.
            return torch.load(self.path, map_location="cpu", weights_only=False)

    def _load_metadata(self) -> dict | None:
        sidecar = self.path.with_suffix(".json")
        if sidecar.exists():
            return json.loads(sidecar.read_text())
        return None

    def _check_supported(self):
        for n in self.nodes:
            arg_nodes = [a for a in n.args if isinstance(a, fx.Node)]
            if len(arg_nodes) > 1:
                raise ModelLoadError(
                    f"node '{n.name}' takes {len(arg_nodes)} inputs (a skip/residual "
                    "connection) -- this simple viewer only supports a plain feedforward "
                    "chain right now."
                )
            if n.op == "call_module":
                mod = self.traced.get_submodule(n.target)
                if not isinstance(mod, nn.Linear) and mod.__class__.__name__ not in ACTIVATION_CLASSES:
                    raise ModelLoadError(
                        f"layer '{n.target}' is a {mod.__class__.__name__}, which this "
                        "simple viewer doesn't support yet (only Linear + simple activations)."
                    )
            elif n.op not in ("placeholder", "call_module"):
                raise ModelLoadError(
                    f"node '{n.name}' ({n.op}) isn't a plain layer call -- this simple "
                    "viewer only supports Linear + activation chains right now."
                )

    def _build_layers(self):
        first_linear = next(
            n for n in self.nodes
            if n.op == "call_module" and isinstance(self.traced.get_submodule(n.target), nn.Linear)
        )
        in_features = self.traced.get_submodule(first_linear.target).in_features

        layers = [{"name": "input", "kind": "input", "n": in_features, "node_id": self.nodes[0].name}]

        idx = 0
        n = len(self.nodes)
        while idx < n:
            node = self.nodes[idx]
            if node.op == "call_module":
                mod = self.traced.get_submodule(node.target)
                if isinstance(mod, nn.Linear):
                    display_node = node
                    activation = None
                    if idx + 1 < n:
                        nxt = self.nodes[idx + 1]
                        if nxt.op == "call_module":
                            nxt_mod = self.traced.get_submodule(nxt.target)
                            act_name = ACTIVATION_CLASSES.get(nxt_mod.__class__.__name__)
                            if act_name:
                                activation = act_name
                                display_node = nxt
                                idx += 1
                    layers.append({
                        "name": node.target,
                        "kind": "linear",
                        "n": mod.out_features,
                        "node_id": display_node.name,
                        "pre_id": node.name,
                        "activation": activation,
                        "weight": mod.weight.detach().tolist(),
                        "bias": mod.bias.detach().tolist() if mod.bias is not None else [0.0] * mod.out_features,
                    })
            idx += 1

        self.layers = layers

    def architecture(self) -> dict:
        return {
            "layers": self.layers,
            "metadata": self.metadata,
            "model_file": self.path.name,
        }

    @torch.no_grad()
    def run_inference(self, features: list[float]) -> dict:
        if len(features) != self.layers[0]["n"]:
            raise ModelLoadError(f"expected {self.layers[0]['n']} input features, got {len(features)}")

        x = torch.tensor(features, dtype=torch.float32)
        if self.metadata and "feature_mean" in self.metadata:
            mean = torch.tensor(self.metadata["feature_mean"], dtype=torch.float32)
            std = torch.tensor(self.metadata["feature_std"], dtype=torch.float32)
            x = (x - mean) / std

        interp = CapturingInterpreter(self.traced)
        interp.run(x)

        activations = {"input": x.tolist()}
        pre_activations = {}
        for layer in self.layers[1:]:
            activations[layer["name"]] = interp.outputs[layer["node_id"]].tolist()
            pre_activations[layer["name"]] = interp.outputs[layer["pre_id"]].tolist()

        result = {"activations": activations, "pre_activations": pre_activations}
        if self.metadata and self.metadata.get("class_names"):
            last = self.layers[-1]
            logits = interp.outputs[last["pre_id"]]
            probs = torch.softmax(logits, dim=0)
            preds = [
                {"label": name, "prob": float(p)}
                for name, p in zip(self.metadata["class_names"], probs)
            ]
            preds.sort(key=lambda p: -p["prob"])
            result["predictions"] = preds
        return result
