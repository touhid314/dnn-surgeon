"""Record native PyTorch forward operations, without an exported graph."""
from __future__ import annotations
import gc
import inspect
import threading
import weakref
import re
from pathlib import Path
import torch
from fastapi import HTTPException
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from model_implementation import resolve_model
_LOCK = threading.Lock()
_CACHE = {}

def describe_arg(value):
    if isinstance(value, torch.Tensor):
        return {"tensor_shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (list, tuple)):
        return [describe_arg(v) for v in value]
    if isinstance(value, dict):
        return {str(k): describe_arg(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)

class ForwardRecorder(TorchDispatchMode):
    def __init__(self, model, weights):
        super().__init__()
        self.nodes, self.edges, self.sources = [], [], {}
        self.initializers, self.external_inputs = [], []
        self.weights = {t["name"]: t for t in weights}
        self.scope = []
        self.module_names = {id(m): n for n, m in model.named_modules()}
        self.module_weights = {}
        for module_name, module in model.named_modules():
            self.module_weights[module_name] = [self.weights[name] for p, _ in module.named_parameters(recurse=False)
                                               if (name := (module_name + "." + p if module_name else p)) in self.weights]
        for name, tensor in model.named_parameters(remove_duplicate=False):
            if name not in self.weights: continue
            self.register(tensor, "main:weight:" + name, name)
            self.initializers.append({"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype), "weight": self.weights[name]})
    def register(self, tensor, producer, value):
        self.sources[id(tensor)] = (weakref.ref(tensor), producer, value)
    def source(self, tensor):
        old = self.sources.get(id(tensor))
        if old and old[0]() is tensor: return old[1], old[2]
        value = f"runtime_input_{len(self.external_inputs)}"
        self.external_inputs.append({"name": value, "shape": list(tensor.shape), "dtype": str(tensor.dtype)})
        producer = "main:input:" + value
        self.register(tensor, producer, value)
        return producer, value
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        inputs = [(t, *self.source(t)) for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)]
        result = func(*args, **kwargs)
        index = len(self.nodes)
        node_id = f"main:node:{index}"
        outputs = []
        for i, tensor in enumerate(tree_flatten(result)[0]):
            if isinstance(tensor, torch.Tensor):
                value = f"op_{index}_output_{i}"
                outputs.append(value)
                self.register(tensor, node_id, value)
        for _, producer, value in inputs: self.edges.append({"from": producer, "to": node_id, "value": value})
        scope = self.scope[-1] if self.scope else "forward"
        weights = [self.weights[v] for _, p, v in inputs if p.startswith("main:weight:") and v in self.weights]
        weights = list({t["name"]: t for t in [*weights, *self.module_weights.get(scope, [])]}.values())
        self.nodes.append({"id": node_id, "index": index, "name": scope + " / " + str(func),
            "op": str(func), "domain": "PyTorch", "inputs": [v for _, _, v in inputs], "outputs": outputs,
            "captured_inputs": [], "subgraphs": [], "weights": weights,
            "attributes": {"module": scope, "input_shapes": [list(t.shape) for t, _, _ in inputs],
                           "arguments": describe_arg(args), "keyword_arguments": describe_arg(kwargs),
                           "output_shapes": [list(t.shape) for t in tree_flatten(result)[0] if isinstance(t, torch.Tensor)]}})
        return result

def capture_execution(path: Path):
    config_path = path.parent / "config.json"
    if not config_path.is_file(): raise HTTPException(400, "config.json is required for native forward capture.")
    key = (str(path.resolve()), tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(path.parent.glob("*.safetensors"))),
           config_path.stat().st_mtime_ns)
    with _LOCK:
        if key in _CACHE: return _CACHE[key]
        from model_architecture import inspect_architecture
        architecture = inspect_architecture(path)
        if not architecture["implementation"].get("can_capture"):
            raise HTTPException(400, architecture["implementation"].get("reason", "Automatic text capture is not supported for this architecture; inspect its forward source instead."))
        config, cls = resolve_model(path.parent)
        model, handles = None, []
        try:
            model = cls.from_pretrained(str(path.parent), local_files_only=True, trust_remote_code=False,
                    dtype=torch.bfloat16, attn_implementation="eager").cpu().eval()
            recorder = ForwardRecorder(model, architecture["tensors"])
            def enter(module, args): recorder.scope.append(recorder.module_names[id(module)] or type(module).__name__)
            def leave(module, args, output): recorder.scope.pop()
            for module in model.modules():
                handles.append(module.register_forward_pre_hook(enter))
                handles.append(module.register_forward_hook(leave))
            input_ids = torch.tensor([[1, 2]], dtype=torch.long)
            mask = torch.ones_like(input_ids)
            recorder.register(input_ids, "main:input:input_ids", "input_ids")
            recorder.register(mask, "main:input:attention_mask", "attention_mask")
            kwargs = {"input_ids": input_ids, "attention_mask": mask, "use_cache": False}
            if "logits_to_keep" in inspect.signature(cls.forward).parameters: kwargs["logits_to_keep"] = 1
            with torch.inference_mode(), recorder: output = model(**kwargs)
            producer, value = recorder.source(output.logits)
            recorder.edges.append({"from": producer, "to": "main:output:logits", "value": value})
            result = {"file": Path(inspect.getsourcefile(cls)).name, "producer": cls.__name__,
                "graphs": [{"id": "main", "name": "Text forward: 2 tokens, no cache",
                    "nodes": recorder.nodes, "edges": recorder.edges,
                    "inputs": [{"name": "input_ids", "shape": [1, 2], "dtype": "int64"},
                               {"name": "attention_mask", "shape": [1, 2], "dtype": "int64"}, *recorder.external_inputs],
                    "outputs": [{"name": "logits", "shape": list(output.logits.shape), "dtype": str(output.logits.dtype)}],
                    "initializers": recorder.initializers}],
                "weight_binding": "Parameters loaded directly from this Safetensors checkpoint.",
                "mode": "Observed CPU forward: token IDs [1, 2], no cache, no image/video inputs."}
            # Provide focused views of actual decoder calls while preserving
            # the tensor dependencies at each module boundary.
            groups = {}
            for node in recorder.nodes:
                scope = node["attributes"]["module"]
                match = re.match(r"^(.*?\.layers\.\d+)(?:\.|$)", scope)
                if match:
                    groups.setdefault(match.group(1), []).append(node)
            for scope, nodes in groups.items():
                graph_id = "module:" + scope
                ids = {n["id"] for n in nodes}
                node_map = {n["id"]: n for n in recorder.nodes}
                boundary_inputs, boundary_outputs, edges = {}, {}, []
                for edge in recorder.edges:
                    if edge["to"] in ids:
                        copied = dict(edge)
                        if edge["from"] not in ids and not edge["from"].startswith("main:weight:"):
                            copied["from"] = graph_id + ":input:" + edge["value"]
                            consumer = node_map[edge["to"]]
                            index = consumer["inputs"].index(edge["value"])
                            shape = consumer["attributes"]["input_shapes"][index]
                            boundary_inputs[edge["value"]] = {"name": edge["value"], "shape": shape, "dtype": "tensor"}
                        edges.append(copied)
                    elif edge["from"] in ids:
                        producer = node_map[edge["from"]]
                        index = producer["outputs"].index(edge["value"])
                        shape = producer["attributes"]["output_shapes"][index]
                        boundary_outputs[edge["value"]] = {"name": edge["value"], "shape": shape, "dtype": "tensor"}
                        copied = dict(edge)
                        copied["to"] = graph_id + ":output:" + edge["value"]
                        if copied not in edges:
                            edges.append(copied)
                result["graphs"].append({"id": graph_id, "name": scope, "nodes": nodes, "edges": edges,
                                          "inputs": list(boundary_inputs.values()), "outputs": list(boundary_outputs.values()),
                                          "initializers": recorder.initializers})
            if len(_CACHE) >= 2: _CACHE.clear()
            _CACHE[key] = result
            return result
        except HTTPException: raise
        except Exception as exc: raise HTTPException(400, f"Native forward capture failed: {type(exc).__name__}: {exc}") from exc
        finally:
            for handle in handles: handle.remove()
            if model is not None: del model
            gc.collect()
