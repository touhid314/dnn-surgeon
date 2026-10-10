"""Summarize every value in a tensor region for an interactive terrain surface."""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from fastapi import HTTPException

from safetensor_inspector import get_tensor


NUMPY_DTYPES = {
    "BOOL": "u1", "U8": "u1", "I8": "i1", "U16": "<u2", "I16": "<i2",
    "U32": "<u4", "I32": "<i4", "U64": "<u8", "I64": "<i8",
    "F16": "<f2", "F32": "<f4", "F64": "<f8", "BF16": "<u2",
}


def vector_plot_scale(path: Path, manifest: dict) -> dict:
    """Common axis bounds for comparing all vector tensors in a checkpoint."""
    vectors = tuple(
        (tensor["file_offsets"][0], tensor["shape"][0], tensor["dtype"])
        for tensor in manifest["tensors"]
        if len(tensor["shape"]) == 1 and tensor["shape"][0] > 0
        and tensor["dtype"] in NUMPY_DTYPES
    )
    stamp = path.stat()
    return _vector_scale_cached(str(path), stamp.st_mtime_ns, stamp.st_size, vectors)


def matrix_plot_scale(path: Path, manifest: dict) -> dict:
    """Shared weight range for matrix terrain, including detail zooms."""
    matrices = tuple(
        (tensor["file_offsets"][0], tensor["elements"], tensor["dtype"])
        for tensor in manifest["tensors"]
        if len(tensor["shape"]) >= 2 and tensor["elements"] > 0
        and tensor["dtype"] in NUMPY_DTYPES
    )
    stamp = path.stat()
    bounds = _vector_scale_cached(str(path), stamp.st_mtime_ns, stamp.st_size, matrices)
    maximum = max(abs(bounds["y_min"]), abs(bounds["y_max"]), 1e-12)
    power = 10 ** math.floor(math.log10(maximum))
    maximum = next(step * power for step in (1, 2, 5, 10) if step * power >= maximum)
    return {"z_min": -maximum, "z_max": maximum}


@lru_cache(maxsize=12)
def _vector_scale_cached(path: str, mtime_ns: int, file_size: int, vectors: tuple) -> dict:
    del mtime_ns, file_size
    minimum, maximum, max_length = 0.0, 0.0, 1
    for offset, length, dtype in vectors:
        max_length = max(max_length, length)
        source = np.memmap(path, mode="r", dtype=NUMPY_DTYPES[dtype], offset=offset, shape=(length,))
        for start in range(0, length, 65536):
            block = source[start:start + 65536]
            values = (np.asarray(block, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else np.asarray(block, dtype=np.float64)
            finite = values[np.isfinite(values)]
            if finite.size:
                minimum = min(minimum, float(finite.min()))
                maximum = max(maximum, float(finite.max()))
        del source
    padding = (maximum - minimum or 1.0) * 0.05
    return {"x_min": 0, "x_max": max_length, "y_min": minimum - padding, "y_max": maximum + padding}


def sample_terrain(
    path: Path, manifest: dict, name: str, row_start: int, row_end: int,
    col_start: int, col_end: int, grid_rows: int, grid_cols: int,
    prefix: tuple[int, ...], flatten: bool = False,
) -> dict:
    tensor = get_tensor(manifest, name)
    shape = tensor["shape"]
    leading_shape = shape[:-2] if len(shape) > 2 and not flatten else []
    rows, cols = shape[-2:] if len(shape) >= 2 else (1, shape[0] if shape else 1)
    if flatten and len(shape) > 2:
        rows = math.prod(shape[:-1])
    if len(prefix) != len(leading_shape) or any(index < 0 or index >= size for index, size in zip(prefix, leading_shape)):
        raise HTTPException(status_code=400, detail="Invalid leading coordinates")
    if not (0 <= row_start < row_end <= rows and 0 <= col_start < col_end <= cols):
        raise HTTPException(status_code=400, detail="Terrain region is outside the tensor")
    if tensor["dtype"] not in NUMPY_DTYPES:
        raise HTTPException(status_code=400, detail=f"Terrain is unavailable for dtype {tensor['dtype']}")
    stamp = path.stat()
    return _sample_cached(
        str(path), stamp.st_mtime_ns, stamp.st_size, tensor["file_offsets"][0],
        tuple(shape), tensor["dtype"], name, row_start, row_end, col_start, col_end,
        grid_rows, grid_cols, prefix, flatten,
    )


def exact_plot_values(path: Path, manifest: dict, name: str, row_start: int,
                      row_end: int, col_start: int, col_end: int, prefix: tuple, flatten: bool = False) -> dict:
    """A contiguous tile with one original weight per vertex; never aggregate."""
    if (row_end - row_start) * (col_end - col_start) > 262144:
        raise HTTPException(status_code=400, detail="Request exact plot values in tiles of at most 262144 weights")
    tensor = get_tensor(manifest, name)
    result = dict(sample_terrain(path, manifest, name, row_start, row_end, col_start,
                                col_end, row_end - row_start, col_end - col_start, prefix, flatten))
    stamp = path.stat()
    result["tensor_summary"] = _tensor_extrema_cached(
        str(path), stamp.st_mtime_ns, stamp.st_size, tensor["file_offsets"][0],
        tensor["elements"], tensor["dtype"],
    )
    result["exact"] = True
    return result


@lru_cache(maxsize=32)
def _tensor_extrema_cached(path: str, mtime_ns: int, file_size: int, offset: int,
                           length: int, dtype: str) -> dict:
    del mtime_ns, file_size
    source = np.memmap(path, mode="r", dtype=NUMPY_DTYPES[dtype], offset=offset, shape=(length,))
    minimum, maximum = float("inf"), float("-inf")
    for start in range(0, length, 65536):
        block = source[start:start + 65536]
        values = (np.asarray(block, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else np.asarray(block, dtype=np.float64)
        if not np.isfinite(values).all():
            raise HTTPException(status_code=400, detail="Plot cannot display non-finite tensor values")
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
    return {"raw_min": minimum, "raw_max": maximum}


@lru_cache(maxsize=12)
def _sample_cached(
    path_string: str, mtime_ns: int, file_size: int, byte_offset: int,
    shape: tuple[int, ...], dtype_name: str, name: str, row_start: int, row_end: int,
    col_start: int, col_end: int, grid_rows: int, grid_cols: int,
    prefix: tuple[int, ...], flatten: bool = False,
) -> dict:
    del mtime_ns, file_size  # Included in the cache key so edits invalidate cached terrain.
    output_rows = min(grid_rows, row_end - row_start)
    output_cols = min(grid_cols, col_end - col_start)
    row_edges = np.linspace(row_start, row_end, output_rows + 1, dtype=np.int64)
    col_edges = np.linspace(col_start, col_end, output_cols + 1, dtype=np.int64)
    column_starts = col_edges[:-1] - col_start
    column_widths = np.diff(col_edges)

    source = np.memmap(path_string, mode="r", dtype=NUMPY_DTYPES[dtype_name], offset=byte_offset, shape=shape or (1,))
    if flatten and len(shape) > 2:
        matrix = source.reshape((math.prod(shape[:-1]), shape[-1]))
    elif len(shape) >= 2:
        matrix = source[prefix] if prefix else source
    elif shape:
        matrix = source.reshape((1, shape[0]))
    else:
        matrix = source.reshape((1, 1))

    means = np.empty((output_rows, output_cols), dtype=np.float64)
    minimums = np.empty_like(means)
    maximums = np.empty_like(means)
    for i, (first, last) in enumerate(zip(row_edges[:-1], row_edges[1:])):
        block = matrix[first:last, col_start:col_end]
        if dtype_name == "BF16":
            values = (np.asarray(block, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            values = np.asarray(block, dtype=np.float64)
        if not np.isfinite(values).all():
            raise HTTPException(status_code=400, detail="Terrain cannot display non-finite tensor values")
        column_means = values.mean(axis=0, dtype=np.float64)
        means[i] = np.add.reduceat(column_means, column_starts) / column_widths
        minimums[i] = np.minimum.reduceat(values.min(axis=0), column_starts)
        maximums[i] = np.maximum.reduceat(values.max(axis=0), column_starts)

    return {
        "name": name,
        "tensor_shape": list(shape),
        "region": [row_start, row_end, col_start, col_end],
        "row_edges": row_edges.tolist(),
        "col_edges": col_edges.tolist(),
        "values": means.tolist(),
        "minimums": minimums.tolist(),
        "maximums": maximums.tolist(),
        "covered_values": (row_end - row_start) * (col_end - col_start),
        "grid_shape": [output_rows, output_cols],
        "summary": {
            "mean_min": float(means.min()),
            "mean_max": float(means.max()),
            "raw_min": float(minimums.min()),
            "raw_max": float(maximums.max()),
        },
    }
