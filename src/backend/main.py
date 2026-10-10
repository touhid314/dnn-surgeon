from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dynamic_model import ModelLoadError
from live_tracer import tracer
from model_architecture import inspect_architecture
from model_registry import get_registry
from safetensor_inspector import available_files, get_tensor, read_manifest, read_matrix, resolve_file, stream_tensor
from terrain_sampler import sample_terrain, vector_plot_scale, matrix_plot_scale, exact_plot_values
from safetensor_inspector import OPENED_FILES
import hashlib
from execution_graph import capture_execution
from safetensor_inspector import MODELS_DIR
import uuid
import shutil

app = FastAPI(title="dnn-surgeon")
from archview import router as archview_router
app.include_router(archview_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache(request, call_next):
    # Local dev tool under active edit -- never let the browser cache a stale response.
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/models")
def list_models():
    registry = get_registry()
    registry.ensure_default()
    return {"models": registry.list_models(), "active": registry.active_name}


class SelectModelRequest(BaseModel):
    name: str


@app.post("/api/models/select")
def select_model(req: SelectModelRequest):
    registry = get_registry()
    try:
        model = registry.select(req.name)
    except ModelLoadError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return model.architecture()


@app.get("/api/model/architecture")
def architecture():
    registry = get_registry()
    registry.ensure_default()
    if registry.active is None:
        raise HTTPException(status_code=404, detail="no models found in models_under_test/")
    return registry.active.architecture()


class InferRequest(BaseModel):
    features: list[float]


@app.post("/api/infer")
def infer(req: InferRequest):
    registry = get_registry()
    if registry.active is None:
        raise HTTPException(status_code=404, detail="no model loaded")
    try:
        return registry.active.run_inference(req.features)
    except ModelLoadError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/safetensors/files")
def safetensor_files():
    return {"files": available_files()}


class OpenSafetensorsRequest(BaseModel):
    path: str


@app.post("/api/safetensors/open")
def open_safetensors(req: OpenSafetensorsRequest):
    discovered = {f["path"] for f in available_files()}
    path = resolve_file(req.path) if req.path in discovered else Path(req.path.strip().strip('"')).expanduser().resolve()
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if path.is_file() and path.suffix == ".safetensors":
        import json
        for index in path.parent.glob("*.safetensors.index.json"):
            try:
                names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                if path.name in names:
                    files = [(path.parent / name).resolve() for name in sorted(names)]
                    if any(file.parent != path.parent for file in files):
                        raise HTTPException(status_code=400, detail="Invalid shard paths in checkpoint index.")
                    break
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise HTTPException(status_code=400, detail="Invalid checkpoint shard index.") from exc
    if not files or any(not p.is_file() or p.suffix != ".safetensors" for p in files):
        raise HTTPException(status_code=400, detail="Choose a Safetensors file or a folder containing Safetensors files.")
    tensors = []
    for file in files:
        tensors.extend(read_manifest(file)["tensors"])
    keys = []
    for file in files:
        key = "opened/" + hashlib.sha256(str(file.parent).encode()).hexdigest()[:12] + "/" + file.name
        OPENED_FILES[key] = file
        keys.append(key)
    return {"file": keys[0]}


@app.post("/api/safetensors/upload")
def upload_safetensors(weights: list[UploadFile] = File(...),
                       sidecars: list[UploadFile] = File(default=[])):
    uploads = [*weights, *sidecars]
    names = [u.filename or "" for u in uploads]
    if any(not name or "/" in name or "\\" in name or name in (".", "..") for name in names):
        raise HTTPException(400, "Invalid upload filename.")
    if len(set(n.lower() for n in names)) != len(names):
        raise HTTPException(400, "Upload filenames must be unique.")
    if not weights or any(not (u.filename or "").endswith(".safetensors") for u in weights):
        raise HTTPException(400, "Safetensors weights are required.")
    if any(u.filename != "config.json" and not (u.filename or "").endswith(".safetensors.index.json") for u in sidecars):
        raise HTTPException(400, "Optional sidecars must be config.json or a Safetensors shard index.")
    if len(weights) > 1 and not any((u.filename or "").endswith(".safetensors.index.json") for u in sidecars):
        raise HTTPException(400, "Upload the Safetensors shard index when providing multiple weight files.")
    folder = MODELS_DIR / ("uploaded-" + uuid.uuid4().hex[:12])
    folder.mkdir(parents=True)
    try:
        for upload in uploads:
            target = folder / upload.filename
            with target.open("wb") as output:
                shutil.copyfileobj(upload.file, output, length=1024 * 1024)
        files = [folder / u.filename for u in weights]
        # Validate the complete checkpoint before publishing it in the picker.
        tensors = [t for file in files for t in read_manifest(file)["tensors"]]
        first = files[0].relative_to(MODELS_DIR).as_posix()
        inspect_architecture(files[0])
        return {"file": first}
    except Exception:
        # This UUID folder was created solely by this request.
        shutil.rmtree(folder)
        raise
    finally:
        for upload in uploads:
            upload.file.close()


@app.get("/api/safetensors/manifest")
def safetensor_manifest(file: str):
    return read_manifest(resolve_file(file))


@app.get("/api/safetensors/matrix")
def safetensor_matrix(
    file: str, name: str, row: int = Query(0, ge=0), col: int = Query(0, ge=0),
    rows: int = Query(32, ge=1, le=128), cols: int = Query(16, ge=1, le=128), prefix: str = "", flatten: bool = False,
):
    try:
        leading = [int(part.strip()) for part in prefix.split(",")] if prefix.strip() else []
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Leading coordinates must be integers") from exc
    path = resolve_file(file)
    return read_matrix(path, read_manifest(path), name, row, col, rows, cols, leading, flatten)


@app.get("/api/safetensors/terrain")
def safetensor_terrain(
    file: str, name: str,
    row_start: int = Query(0, ge=0), row_end: int = Query(..., ge=1),
    col_start: int = Query(0, ge=0), col_end: int = Query(..., ge=1),
    grid_rows: int = Query(128, ge=1, le=192),
    grid_cols: int = Query(128, ge=1, le=4096), prefix: str = "",
):
    try:
        leading = tuple(int(part.strip()) for part in prefix.split(",")) if prefix.strip() else ()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Leading coordinates must be integers") from exc
    path = resolve_file(file)
    manifest = read_manifest(path)
    if grid_cols > 192 and len(get_tensor(manifest, name)["shape"]) != 1:
        raise HTTPException(status_code=400, detail="Large terrain grids are only available for 1D tensors")
    return sample_terrain(
        path, manifest, name, row_start, row_end, col_start, col_end,
        grid_rows, grid_cols, leading,
    )


@app.get("/api/safetensors/vector-plot-scale")
def safetensor_vector_plot_scale(file: str):
    path = resolve_file(file)
    return vector_plot_scale(path, read_manifest(path))


@app.get("/api/safetensors/plot-values")
def safetensor_exact_plot(file: str, name: str,
                         row_start: int = Query(0, ge=0), row_end: int = Query(..., ge=1),
                         col_start: int = Query(0, ge=0), col_end: int = Query(..., ge=1), prefix: str = "", flatten: bool = False):
    try:
        leading = tuple(int(part.strip()) for part in prefix.split(",")) if prefix.strip() else ()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Leading coordinates must be integers") from exc
    path = resolve_file(file)
    return exact_plot_values(path, read_manifest(path), name, row_start, row_end, col_start, col_end, leading, flatten)


@app.get("/api/safetensors/matrix-plot-scale")
def safetensor_matrix_plot_scale(file: str):
    path = resolve_file(file)
    return matrix_plot_scale(path, read_manifest(path))


class ExecutionRequest(BaseModel):
    file: str


@app.post("/api/safetensors/execution")
def safetensor_execution(req: ExecutionRequest):
    return capture_execution(resolve_file(req.file))


@app.get("/api/safetensors/architecture")
def safetensor_architecture(file: str):
    return inspect_architecture(resolve_file(file))


class TraceStartRequest(BaseModel):
    file: str
    text: str | None = None
    token_ids: list[int] | None = None


@app.post("/api/trace/start")
def trace_start(req: TraceStartRequest):
    return tracer.start(resolve_file(req.file), req.file, req.text, req.token_ids)


@app.post("/api/trace/{session_id}/step")
def trace_step(session_id: str):
    return tracer.step(session_id)


@app.post("/api/trace/{session_id}/continue")
def trace_continue(session_id: str):
    return tracer.continue_greedy(session_id)


@app.get("/api/trace/{session_id}")
def trace_status(session_id: str):
    return tracer.status(session_id)


@app.get("/api/trace/{session_id}/window")
def trace_window(
    session_id: str, cycle: int = Query(0, ge=0), stage: int = Query(0, ge=0),
    row: int = Query(0, ge=0), col: int = Query(0, ge=0),
    rows: int = Query(20, ge=1, le=64), cols: int = Query(12, ge=1, le=32),
):
    return tracer.window(session_id, cycle, stage, row, col, rows, cols)


@app.delete("/api/trace/{session_id}")
def trace_reset(session_id: str):
    return tracer.reset(session_id)


@app.get("/api/safetensors/tensor.bin")
def safetensor_tensor_bytes(file: str, name: str):
    path = resolve_file(file)
    return stream_tensor(path, read_manifest(path), name)


@app.get("/api/safetensors/original")
def safetensor_original(file: str):
    path = resolve_file(file)
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
