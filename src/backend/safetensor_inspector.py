"""Read Safetensors headers and scalar values without loading whole tensors."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from model_registry import MODELS_DIR


DTYPE_FORMATS = {
    "BOOL": "?",
    "U8": "B",
    "I8": "b",
    "U16": "H",
    "I16": "h",
    "U32": "I",
    "I32": "i",
    "U64": "Q",
    "I64": "q",
    "F16": "e",
    "F32": "f",
    "F64": "d",
}
DTYPE_SIZES = {name: struct.calcsize("<" + fmt) for name, fmt in DTYPE_FORMATS.items()}
DTYPE_SIZES["BF16"] = 2
MAX_HEADER_BYTES = 100_000_000
OPENED_FILES: dict[str, Path] = {}


def available_files() -> list[dict]:
    return [
        {"path": path.relative_to(MODELS_DIR).as_posix(), "size_bytes": path.stat().st_size}
        for path in sorted(MODELS_DIR.rglob("*.safetensors"))
        if path.is_file()
    ] + [{"path": key, "size_bytes": path.stat().st_size} for key, path in OPENED_FILES.items() if path.is_file()]


def resolve_file(relative_path: str) -> Path:
    # Match the discovered files exactly; user input never becomes an arbitrary path.
    if relative_path not in {entry["path"] for entry in available_files()}:
        raise HTTPException(status_code=404, detail="Safetensors file not found")
    return OPENED_FILES.get(relative_path, MODELS_DIR / Path(relative_path))


def read_manifest(path: Path) -> dict:
    file_size = path.stat().st_size
    try:
        with path.open("rb") as stream:
            first_eight = stream.read(8)
            if len(first_eight) != 8:
                raise HTTPException(status_code=400, detail="Safetensors header is incomplete")
            header_size = struct.unpack("<Q", first_eight)[0]
            if header_size > MAX_HEADER_BYTES or header_size > file_size - 8:
                raise HTTPException(status_code=400, detail="Invalid Safetensors header size")
            raw_header = stream.read(header_size).decode("utf-8")
        header = json.loads(raw_header)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid Safetensors header") from exc

    data_start = 8 + header_size
    tensors = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        try:
            start, end = info["data_offsets"]
            shape = info["shape"]
            dtype = info["dtype"]
            count = math.prod(shape)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid tensor header: {name}") from exc
        if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start or data_start + end > file_size:
            raise HTTPException(status_code=400, detail=f"Invalid data offsets: {name}")
        if dtype in DTYPE_SIZES and end - start != count * DTYPE_SIZES[dtype]:
            raise HTTPException(status_code=400, detail=f"Invalid tensor byte count: {name}")
        tensors.append({
            "name": name,
            "dtype": dtype,
            "shape": shape,
            "elements": count,
            "bytes": end - start,
            "data_offsets": [start, end],
            "file_offsets": [data_start + start, data_start + end],
        })
    return {
        "file_size": file_size,
        "header_size": header_size,
        "data_start": data_start,
        "metadata": header.get("__metadata__", {}),
        "raw_header": raw_header,
        "tensors": tensors,
    }


def get_tensor(manifest: dict, name: str) -> dict:
    for tensor in manifest["tensors"]:
        if tensor["name"] == name:
            return tensor
    raise HTTPException(status_code=404, detail="Tensor not found")


def _display_value(raw: bytes, dtype: str):
    if dtype == "BF16":
        value = struct.unpack("<f", b"\0\0" + raw)[0]
    else:
        value = struct.unpack("<" + DTYPE_FORMATS[dtype], raw)[0]
    # Strings preserve the full Python numeric representation, including -0.0,
    # non-finite floats and integers larger than JavaScript's safe integer range.
    return repr(value)


def read_matrix(
    path: Path, manifest: dict, name: str, row: int, col: int,
    rows: int, cols: int, prefix: list[int], flatten: bool = False,
) -> dict:
    tensor = get_tensor(manifest, name)
    dtype = tensor["dtype"]
    if dtype not in DTYPE_SIZES:
        raise HTTPException(status_code=400, detail=f"Numeric display is unavailable for dtype {dtype}; raw bytes can still be downloaded")
    shape = tensor["shape"]
    leading_shape = shape[:-2] if len(shape) > 2 and not flatten else []
    if len(prefix) != len(leading_shape) or any(index < 0 or index >= size for index, size in zip(prefix, leading_shape)):
        raise HTTPException(status_code=400, detail="Invalid leading coordinates")
    matrix_rows, matrix_cols = shape[-2:] if len(shape) >= 2 else (1, shape[0] if shape else 1)
    if flatten and len(shape) > 2:
        matrix_rows = math.prod(shape[:-1])
    if row >= matrix_rows or col >= matrix_cols:
        raise HTTPException(status_code=400, detail="Matrix position is outside the tensor")

    prefix_index = 0
    for index, size in zip(prefix, leading_shape):
        prefix_index = prefix_index * size + index
    base_index = prefix_index * matrix_rows * matrix_cols
    row_count = min(rows, matrix_rows - row)
    col_count = min(cols, matrix_cols - col)
    width = DTYPE_SIZES[dtype]
    cells = []
    with path.open("rb") as stream:
        for row_index in range(row, row + row_count):
            flat_start = base_index + row_index * matrix_cols + col
            file_start = tensor["file_offsets"][0] + flat_start * width
            stream.seek(file_start)
            data = stream.read(col_count * width)
            if len(data) != col_count * width:
                raise HTTPException(status_code=400, detail="Tensor data is incomplete")
            entries = []
            for column_index in range(col_count):
                raw = data[column_index * width:(column_index + 1) * width]
                flat_index = flat_start + column_index
                coords = prefix + [row_index, col + column_index] if len(shape) >= 2 else ([col + column_index] if shape else [])
                if flatten and len(shape) > 2:
                    remaining = flat_index
                    coords = []
                    for size in reversed(shape):
                        coords.insert(0, remaining % size)
                        remaining //= size
                entries.append({
                    "index": flat_index,
                    "coordinates": coords,
                    "value": _display_value(raw, dtype),
                    "hex": raw.hex(" "),
                    "file_offset": file_start + column_index * width,
                })
            cells.append(entries)
    return {
        "name": name,
        "shape": [matrix_rows, matrix_cols],
        "prefix": prefix,
        "row": row,
        "col": col,
        "cells": cells,
    }


def stream_tensor(path: Path, manifest: dict, name: str) -> StreamingResponse:
    tensor = get_tensor(manifest, name)
    start, end = tensor["file_offsets"]

    def chunks():
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end - start
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(
        chunks(),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{name.replace("/", "_")}.bin"',
            "Content-Length": str(tensor["bytes"]),
            "X-Tensor-Dtype": tensor["dtype"],
            "X-Tensor-Shape": json.dumps(tensor["shape"]),
        },
    )
