"""Resolve native Transformers models and inspect their actual Python modules."""
from __future__ import annotations
import inspect
import json
import os
from functools import lru_cache
from pathlib import Path
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

def resolve_model(folder: Path):
    import transformers
    from transformers import AutoConfig, PreTrainedModel
    config = AutoConfig.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    for name in config.architectures or []:
        cls = getattr(transformers, name, None)
        if isinstance(cls, type) and issubclass(cls, PreTrainedModel):
            return config, cls
    raise ValueError("No native Transformers implementation is registered for this architecture.")

@lru_cache(maxsize=4)
def _inspect(folder: str, config_text: str):
    import transformers
    from accelerate import init_empty_weights
    config, cls = resolve_model(Path(folder))
    with init_empty_weights(include_buffers=True):
        model = cls(config)
    classes, modules = {}, []
    for name, module in model.named_modules():
        typ = type(module)
        key = typ.__module__ + "." + typ.__qualname__
        if key not in classes:
            method = typ.forward
            try:
                code, line = inspect.getsourcelines(method)
                source = {"file": inspect.getsourcefile(method), "line": line, "code": "".join(code)}
            except (OSError, TypeError):
                source = {"file": None, "line": None, "code": "Source unavailable for this built-in module."}
            classes[key] = {"name": typ.__name__, **source}
        attrs = {}
        for attr in ("approximate", "eps", "variance_epsilon", "normalized_shape", "in_features", "out_features", "num_embeddings", "embedding_dim",
                     "in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "groups", "hidden_size", "intermediate_size",
                     "num_heads", "head_dim", "num_key_value_groups", "num_v_heads", "num_k_heads", "head_k_dim", "head_v_dim",
                     "key_dim", "value_dim", "conv_kernel_size", "scaling", "is_causal", "use_postshuffle_norm"):
            value = getattr(module, attr, None)
            if isinstance(value, (str, int, float, bool, list, tuple)):
                attrs[attr] = list(value) if isinstance(value, (list, tuple)) else value
        if hasattr(module, "bias"):
            attrs["bias"] = module.bias is not None
        if hasattr(module, "act_fn"):
            attrs["activation"] = type(module.act_fn).__name__
        modules.append({"name": name, "class": key, "attributes": attrs,
                        "parameters": [p for p, _ in module.named_parameters(recurse=False)]})
    return {"available": True, "class": cls.__name__, "version": transformers.__version__,
            "file": inspect.getsourcefile(cls), "classes": classes, "modules": modules,
            "can_capture": config.model_type in ("qwen2", "qwen3_5", "qwen3", "llama", "mistral", "gpt2")}

def inspect_implementation(folder: Path, config: dict):
    if not config:
        return {"available": False, "can_capture": False,
                "reason": "Add config.json beside the weights to resolve the model implementation."}
    try:
        return _inspect(str(folder.resolve()), json.dumps(config, sort_keys=True))
    except Exception as exc:
        return {"available": False, "can_capture": False,
                "reason": f"Could not load the native model implementation: {type(exc).__name__}: {exc}"}
