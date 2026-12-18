"""Pure-stdlib NumPy .npy v1.0 float32 reader/writer and exact vector math helpers."""

from __future__ import annotations

import ast
import math
import struct
from pathlib import Path
from typing import Sequence

NPY_MAGIC = b"\x93NUMPY"
_DTYPE_STRUCT_MAP: dict[str, tuple[str, int]] = {
    "<f4": ("<f", 4),
    "<f8": ("<d", 8),
    "<f2": ("<e", 2),
}


class NpyFormatError(ValueError):
    """Raised when a .npy file has an invalid header, dtype, or payload length."""


def pack_f32_vector(values: Sequence[float]) -> tuple[bytes, tuple[float, ...]]:
    """Pack a sequence of floats to exact little-endian IEEE-754 float32 bytes.

    Validates finiteness both before and after float32 conversion so overflow to Inf
    is never silently accepted.
    """
    raw_floats: list[float] = []
    for idx, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"vector element at index {idx} must be numeric, got {type(val).__name__}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"non-finite vector element at index {idx}: {val!r}")
        raw_floats.append(fval)

    dim = len(raw_floats)
    try:
        blob = struct.pack(f"<{dim}f", *raw_floats)
    except OverflowError as exc:
        raise ValueError(f"float32 overflow while packing vector: {exc}") from exc

    unpacked = struct.unpack(f"<{dim}f", blob)
    for idx, f32 in enumerate(unpacked):
        if not math.isfinite(f32):
            raise ValueError(f"float32 conversion produced non-finite value at index {idx}")
    return blob, unpacked


def unpack_f32_vector(blob: bytes) -> tuple[float, ...]:
    """Unpack little-endian IEEE-754 float32 bytes to a tuple of Python floats."""
    if len(blob) % 4 != 0:
        raise ValueError(f"float32 vector byte length must be a multiple of 4, got {len(blob)}")
    dim = len(blob) // 4
    return struct.unpack(f"<{dim}f", blob)


def l2_norm(values: Sequence[float]) -> float:
    """Compute exact L2 norm using math.fsum for numerical stability."""
    return math.sqrt(math.fsum(v * v for v in values))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"vector dimension mismatch: {len(a)} != {len(b)}")
    na = l2_norm(a)
    nb = l2_norm(b)
    if na == 0.0 or nb == 0.0:
        raise ValueError("cannot compute cosine similarity with zero-norm vector")
    dot = math.fsum(x * y for x, y in zip(a, b))
    return dot / (na * nb)


def encode_npy_v1_f32_bytes(row_blobs: Sequence[bytes], dim: int) -> bytes:
    """Encode a 2D (N, dim) matrix of raw <f4 row byte strings as a standard NumPy .npy v1.0 file."""
    if dim <= 0:
        raise NpyFormatError(f"dim must be positive, got {dim}")
    expected_row_bytes = dim * 4
    for idx, row in enumerate(row_blobs):
        if len(row) != expected_row_bytes:
            raise NpyFormatError(
                f"row {idx} byte length {len(row)} != expected {expected_row_bytes} (dim={dim})"
            )

    n_rows = len(row_blobs)
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({n_rows}, {dim}), }}"
    header_bytes = header_dict.encode("ascii")

    # v1.0 preamble is 6 (magic) + 2 (version) + 2 (uint16 header_len) = 10 bytes.
    # Pad with ASCII spaces + trailing '\n' to a 64-byte alignment boundary.
    preamble_len = 10
    total_unpadded = preamble_len + len(header_bytes) + 1  # +1 for '\n'
    pad_len = (64 - (total_unpadded % 64)) % 64
    padded_header = header_bytes + (b" " * pad_len) + b"\n"

    if len(padded_header) > 0xFFFF:
        raise NpyFormatError(f"v1.0 .npy header exceeds 65535 bytes ({len(padded_header)})")

    preamble = NPY_MAGIC + b"\x01\x00" + struct.pack("<H", len(padded_header))
    return b"".join([preamble, padded_header, *row_blobs])


def write_npy_v1_f32(path: str | Path, row_blobs: Sequence[bytes], dim: int) -> int:
    """Write a 2D (N, dim) <f4 matrix to path in standard .npy v1.0 format; return byte length."""
    payload = encode_npy_v1_f32_bytes(row_blobs, dim)
    with open(path, "wb") as fh:
        fh.write(payload)
    return len(payload)


def parse_npy_bytes(data: bytes) -> tuple[dict[str, object], bytes]:
    """Parse a NumPy .npy v1.0/v2.0 binary payload into (header_dict, raw_data_bytes)."""
    if len(data) < 10 or data[:6] != NPY_MAGIC:
        raise NpyFormatError("missing \\x93NUMPY magic header")
    major, minor = data[6], data[7]
    if (major, minor) == (1, 0):
        (header_len,) = struct.unpack_from("<H", data, 8)
        header_start = 10
    elif (major, minor) == (2, 0):
        if len(data) < 12:
            raise NpyFormatError("truncated .npy v2.0 header")
        (header_len,) = struct.unpack_from("<I", data, 8)
        header_start = 12
    else:
        raise NpyFormatError(f"unsupported .npy version {major}.{minor}")

    header_end = header_start + header_len
    if header_end > len(data):
        raise NpyFormatError("truncated .npy header payload")
    header_raw = data[header_start:header_end]
    if not header_raw.endswith(b"\n"):
        raise NpyFormatError(".npy header must end with newline")

    try:
        header_text = header_raw.decode("latin1")
        header = ast.literal_eval(header_text)
    except Exception as exc:
        raise NpyFormatError(f"invalid .npy header literal: {exc}") from exc

    if not isinstance(header, dict):
        raise NpyFormatError(".npy header is not a dict")
    for req_key in ("descr", "fortran_order", "shape"):
        if req_key not in header:
            raise NpyFormatError(f".npy header missing required key {req_key!r}")
    if header["fortran_order"] is not False:
        raise NpyFormatError("only C-order (fortran_order=False) .npy files are supported")

    descr = header["descr"]
    if not isinstance(descr, str) or descr not in _DTYPE_STRUCT_MAP:
        raise NpyFormatError(f"unsupported .npy dtype {descr!r}")
    shape = header["shape"]
    if not isinstance(shape, tuple) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise NpyFormatError(f"invalid .npy shape {shape!r}")

    _fmt, itemsize = _DTYPE_STRUCT_MAP[descr]
    elem_count = 1
    for dim in shape:
        elem_count *= dim
    expected_bytes = elem_count * itemsize
    body = data[header_end:]
    if len(body) != expected_bytes:
        raise NpyFormatError(
            f".npy payload byte length {len(body)} != expected {expected_bytes} for shape {shape}"
        )
    return header, body


def read_npy_f32_rows(path: str | Path) -> tuple[tuple[int, int], list[bytes]]:
    """Read a 2D <f4 .npy file and return ((n_rows, dim), [row_bytes, ...])."""
    data = Path(path).read_bytes()
    header, body = parse_npy_bytes(data)
    if header["descr"] != "<f4":
        raise NpyFormatError(f"expected '<f4' dtype, got {header['descr']!r}")
    shape = header["shape"]
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise NpyFormatError(f"expected 2D shape, got {shape!r}")
    n_rows, dim = int(shape[0]), int(shape[1])
    row_size = dim * 4
    rows = [body[i * row_size : (i + 1) * row_size] for i in range(n_rows)]
    return (n_rows, dim), rows
