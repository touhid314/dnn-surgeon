"""Dispatch staged inference to the selected local Archview runtime adapter."""
from importlib.util import spec_from_file_location, module_from_spec
import sys
from fastapi import HTTPException

class LiveTracer:
    def __init__(self):
        self.adapter = None
        self.package = None

    def start(self, path, file, text, token_ids):
        from archview import model_package, folder, manifest, relative_path
        state = model_package(file)
        if not state['ready']:
            raise HTTPException(400, 'This checkpoint has no Archview trace adapter')
        base = folder(state['id'])
        adapter_name = manifest(base).get('runtime', {}).get('traceAdapter')
        if not adapter_name:
            raise HTTPException(400, 'This Archview does not provide staged inference')
        if self.package != base:
            adapter_path = (base / str(relative_path(adapter_name))).resolve()
            if not adapter_path.is_relative_to(base) or not adapter_path.is_file():
                raise HTTPException(400, 'Invalid Archview trace adapter')
            spec = spec_from_file_location('archview_trace_adapter', adapter_path)
            module = module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            self.adapter = module.tracer
            self.package = base
        return self.adapter.start(path, file, text, token_ids)

    def __getattr__(self, name):
        if self.adapter is None:
            raise HTTPException(404, 'No active trace session')
        return getattr(self.adapter, name)

tracer = LiveTracer()
