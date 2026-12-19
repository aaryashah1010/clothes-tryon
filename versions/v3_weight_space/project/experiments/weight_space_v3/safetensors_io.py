"""Minimal dependency-free safetensors reader/writer used by the depth-prune
experiment.

Why not the ``safetensors`` package: the Stage-1 CPU image is numpy-only on
purpose, and building a compact checkpoint must stream raw tensor bytes
instead of materialising a 7.2 GiB state dict. Everything here copies the
ORIGINAL little-endian payload verbatim, so no dtype is converted and the
candidate's tensors are bit-identical to the base checkpoint's.

Layout (safetensors v0.4): ``<u64 header_len><header json><payload>``, where
``header[name] = {"dtype", "shape", "data_offsets": [begin, end]}`` and the
offsets are relative to the start of the payload.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

COPY_CHUNK = 1 << 22  # 4 MiB

# dtype -> (bytes per element, numpy view dtype or None when it needs decoding)
DTYPES = {
    "F64": (8, np.float64), "F32": (4, np.float32), "F16": (2, np.float16),
    "BF16": (2, None), "F8_E4M3": (1, None), "F8_E5M2": (1, None),
    "I64": (8, np.int64), "I32": (4, np.int32), "I16": (2, np.int16), "I8": (1, np.int8),
    "U8": (1, np.uint8), "BOOL": (1, np.bool_),
}


class SafetensorsError(ValueError):
    pass


def read_header(path) -> tuple[dict, int]:
    """Return ``(header_dict, payload_start_offset)``. Reads only the header."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SafetensorsError(f"{path}: file too short for a safetensors header")
        n = struct.unpack("<Q", raw)[0]
        if n <= 0 or n > (1 << 28):
            raise SafetensorsError(f"{path}: implausible header length {n}")
        header = json.loads(f.read(n))
    return header, 8 + n


def tensor_entries(header: dict) -> dict:
    return {k: v for k, v in header.items() if k != "__metadata__"}


def numel(shape) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def nbytes(meta: dict) -> int:
    begin, end = meta["data_offsets"]
    return int(end) - int(begin)


def check_entry(name: str, meta: dict) -> None:
    dtype = meta.get("dtype")
    if dtype not in DTYPES:
        raise SafetensorsError(f"{name}: unsupported dtype {dtype!r}")
    expect = numel(meta["shape"]) * DTYPES[dtype][0]
    if nbytes(meta) != expect:
        raise SafetensorsError(f"{name}: data_offsets span {nbytes(meta)} B, shape/dtype need {expect} B")


def read_tensor_float32(path, header: dict, payload_start: int, name: str) -> np.ndarray:
    """Load ONE tensor as float32 (BF16/F16 decoded). For analysis only."""
    meta = tensor_entries(header)[name]
    check_entry(name, meta)
    begin, end = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(payload_start + int(begin))
        buf = f.read(int(end) - int(begin))
    dtype = meta["dtype"]
    if dtype == "BF16":
        arr = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        view = DTYPES[dtype][1]
        if view is None:
            raise SafetensorsError(f"{name}: dtype {dtype} cannot be decoded to float32 here")
        arr = np.frombuffer(buf, dtype=view).astype(np.float32)
    return arr.reshape([int(s) for s in meta["shape"]]).copy()


class CopySource:
    """A tensor to copy verbatim from an existing safetensors file."""

    __slots__ = ("path", "payload_start", "meta")

    def __init__(self, path, payload_start: int, meta: dict):
        self.path = Path(path)
        self.payload_start = int(payload_start)
        self.meta = meta

    @property
    def dtype(self) -> str:
        return self.meta["dtype"]

    @property
    def shape(self) -> list:
        return [int(s) for s in self.meta["shape"]]

    @property
    def size(self) -> int:
        return nbytes(self.meta)


RAW_VIEW = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def read_tensor_raw(src: CopySource) -> np.ndarray:
    """Load ONE tensor's stored bits as an unsigned-integer array of its shape.

    No dtype conversion happens: slicing this array and writing it back with
    :class:`ArraySource` keeps every surviving element bit-identical (BF16
    included), which is what a structural edit must guarantee.
    """
    check_entry("<raw>", src.meta)
    begin, end = src.meta["data_offsets"]
    with open(src.path, "rb") as f:
        f.seek(src.payload_start + int(begin))
        buf = f.read(int(end) - int(begin))
    width = DTYPES[src.dtype][0]
    return np.frombuffer(buf, dtype=RAW_VIEW[width]).reshape(src.shape)


class ArraySource:
    """A tensor whose (already sliced) raw bytes are held in memory."""

    __slots__ = ("data", "meta")

    def __init__(self, dtype: str, shape, data: bytes):
        if dtype not in DTYPES:
            raise SafetensorsError(f"unsupported dtype {dtype!r}")
        self.data = bytes(data)
        self.meta = {"dtype": dtype, "shape": [int(s) for s in shape], "data_offsets": [0, len(self.data)]}
        check_entry("<array>", self.meta)

    @classmethod
    def from_raw(cls, dtype: str, raw: np.ndarray) -> "ArraySource":
        return cls(dtype, raw.shape, np.ascontiguousarray(raw).tobytes())

    @property
    def dtype(self) -> str:
        return self.meta["dtype"]

    @property
    def shape(self) -> list:
        return list(self.meta["shape"])

    @property
    def size(self) -> int:
        return len(self.data)


def write_safetensors(dst, sources: dict, metadata: dict | None = None) -> dict:
    """Write ``{name: CopySource | ArraySource}`` to ``dst``, streaming the payload bytes.

    Tensor order is the dict's insertion order; offsets are assigned densely.
    Returns ``{"bytes": total_file_bytes, "params": total_elements}``.
    """
    dst = Path(dst)
    if dst.exists():
        raise SafetensorsError(f"{dst} already exists; refusing to overwrite a checkpoint file")
    header, offset, params = {}, 0, 0
    for name, src in sources.items():
        check_entry(name, src.meta)
        size = src.size
        header[name] = {"dtype": src.dtype, "shape": src.shape, "data_offsets": [offset, offset + size]}
        offset += size
        params += numel(src.shape)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(blob)) % 8  # keep the payload 8-byte aligned
    blob += b" " * pad
    tmp = dst.with_suffix(dst.suffix + ".partial")
    written = 0
    try:
        with open(tmp, "wb") as out:
            out.write(struct.pack("<Q", len(blob)))
            out.write(blob)
            for name, src in sources.items():
                if isinstance(src, ArraySource):
                    out.write(src.data)
                    written += src.size
                    continue
                begin = int(src.meta["data_offsets"][0])
                remaining = src.size
                with open(src.path, "rb") as f:
                    f.seek(src.payload_start + begin)
                    while remaining:
                        chunk = f.read(min(COPY_CHUNK, remaining))
                        if not chunk:
                            raise SafetensorsError(f"{name}: source file ended {remaining} B early")
                        out.write(chunk)
                        remaining -= len(chunk)
                        written += len(chunk)
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    if written != offset:
        raise SafetensorsError(f"wrote {written} payload bytes, expected {offset}")
    return {"bytes": 8 + len(blob) + offset, "payload_bytes": offset, "params": params,
            "tensors": len(sources)}


def collect_sources(files) -> dict:
    """Map every tensor name in ``files`` to a :class:`CopySource`.

    Accepts a single file or a sharded set; duplicate names are an error.
    """
    sources = {}
    for path in files:
        header, start = read_header(path)
        for name, meta in tensor_entries(header).items():
            if name in sources:
                raise SafetensorsError(f"tensor {name!r} appears in more than one shard")
            check_entry(name, meta)
            sources[name] = CopySource(path, start, meta)
    return sources
