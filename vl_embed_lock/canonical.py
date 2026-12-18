"""Pure-stdlib canonical hashing, strict RFC-8259 JSON, and binary structural fingerprinting."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

ALLOWED_MODALITIES: tuple[str, ...] = ("image", "mesh", "audio", "text", "binary")

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_SOF_MARKERS = frozenset(
    {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
)


class CanonicalJSONError(ValueError):
    """Raised when input violates strict RFC-8259 canonical JSON rules."""


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> tuple[str, int]:
    """Stream-hash a file and return (hex_sha256, byte_size)."""
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _validate_string(value: str) -> None:
    """Reject lone UTF-16 surrogates in strings."""
    for ch in value:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise CanonicalJSONError(f"lone surrogate code point U+{code:04X} is forbidden")


def _validate_float(value: float) -> None:
    """Reject NaN, Infinity, -Infinity, and negative zero (-0.0)."""
    if not math.isfinite(value):
        raise CanonicalJSONError(f"non-finite float {value!r} is forbidden")
    if value == 0.0 and math.copysign(1.0, value) < 0.0:
        raise CanonicalJSONError("negative zero (-0.0) is forbidden")


def _validate_canonical_value(obj: Any) -> None:
    """Recursively validate a Python structure for strict canonical JSON encoding."""
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        return
    if isinstance(obj, float):
        _validate_float(obj)
        return
    if isinstance(obj, str):
        _validate_string(obj)
        return
    if isinstance(obj, list):
        for item in obj:
            _validate_canonical_value(item)
        return
    if isinstance(obj, dict):
        for key, val in obj.items():
            if type(key) is not str:
                raise CanonicalJSONError(f"JSON object key must be str, got {type(key).__name__}")
            _validate_string(key)
            _validate_canonical_value(val)
        return
    raise CanonicalJSONError(f"unsupported type for canonical JSON: {type(obj).__name__}")


def _reject_constant(token: str) -> Any:
    raise CanonicalJSONError(f"non-standard JSON constant is forbidden: {token!r}")


def _parse_strict_float(token: str) -> float:
    val = float(token)
    _validate_float(val)
    return val


def _parse_strict_int(token: str) -> int:
    val = int(token)
    if val == 0 and token.startswith("-"):
        raise CanonicalJSONError("negative zero (-0) is forbidden")
    return val


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        _validate_string(key)
        if key in out:
            raise CanonicalJSONError(f"duplicate JSON object key: {key!r}")
        out[key] = val
    return out


def strict_json_loads(raw: str | bytes) -> Any:
    """Parse RFC-8259 JSON strictly: rejects duplicate keys, NaN/Inf, -0.0, and lone surrogates."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise CanonicalJSONError(f"invalid UTF-8 JSON input: {exc}") from exc
    elif isinstance(raw, str):
        _validate_string(raw)
        text = raw
    else:
        raise CanonicalJSONError(f"expected str or bytes, got {type(raw).__name__}")

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_float=_parse_strict_float,
            parse_int=_parse_strict_int,
            parse_constant=_reject_constant,
        )
    except CanonicalJSONError:
        raise
    except json.JSONDecodeError as exc:
        raise CanonicalJSONError(f"invalid JSON: {exc}") from exc

    _validate_canonical_value(parsed)
    return parsed


def canonical_json_dumps(obj: Any) -> str:
    """Encode a validated JSON value with deterministic sorted keys and compact separators."""
    _validate_canonical_value(obj)
    encoded = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    # Verify strict UTF-8 encodability as a final guard against surrogates.
    encoded.encode("utf-8", errors="strict")
    return encoded


def canonical_json_bytes(obj: Any) -> bytes:
    """Encode a validated JSON value to canonical UTF-8 bytes."""
    return canonical_json_dumps(obj).encode("utf-8", errors="strict")


def canonical_json_sha256(obj: Any) -> str:
    """Return SHA-256 hex digest of canonical UTF-8 JSON bytes."""
    return sha256_bytes(canonical_json_bytes(obj))


def json_type_name(value: Any) -> str:
    """Return canonical JSON type label for metadata schema drift checks."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "object"
    raise CanonicalJSONError(f"unsupported metadata value type: {type(value).__name__}")


def extract_metadata_schema(metadata: dict[str, Any]) -> dict[str, str]:
    """Return sorted key -> JSON type map for top-level metadata fields."""
    if not isinstance(metadata, dict):
        raise CanonicalJSONError("metadata must be a JSON object")
    return {k: json_type_name(v) for k, v in sorted(metadata.items())}


def _parse_tiff_orientation(tiff: bytes) -> int | None:
    """Parse EXIF Orientation tag (0x0112) from a little-endian (II) or big-endian (MM) TIFF block."""
    if len(tiff) < 8:
        return None
    order_bytes = tiff[0:2]
    if order_bytes == b"II":
        endian = "<"
    elif order_bytes == b"MM":
        endian = ">"
    else:
        return None

    magic, ifd0_offset = struct.unpack_from(f"{endian}HI", tiff, 2)
    if magic != 42:
        return None
    if ifd0_offset < 8 or ifd0_offset + 2 > len(tiff):
        return None

    (num_entries,) = struct.unpack_from(f"{endian}H", tiff, ifd0_offset)
    entry_offset = ifd0_offset + 2
    for _ in range(num_entries):
        if entry_offset + 12 > len(tiff):
            break
        tag, field_type, count = struct.unpack_from(f"{endian}HHI", tiff, entry_offset)
        val_field = tiff[entry_offset + 8 : entry_offset + 12]
        if tag == 0x0112 and count >= 1:
            if field_type == 3:  # SHORT (uint16)
                (orient,) = struct.unpack_from(f"{endian}H", val_field, 0)
                return int(orient)
            if field_type == 4:  # LONG (uint32)
                (orient,) = struct.unpack_from(f"{endian}I", val_field, 0)
                return int(orient)
            if field_type == 1:  # BYTE (uint8)
                return int(val_field[0])
        entry_offset += 12
    return None


def _parse_jpeg(data: bytes) -> dict[str, Any]:
    """Parse JPEG SOF dimensions/components and APP1 EXIF Orientation tag (0x0112)."""
    info: dict[str, Any] = {
        "format": "jpeg",
        "width": None,
        "height": None,
        "precision": None,
        "components": None,
        "exif_orientation": None,
    }
    n = len(data)
    pos = 2  # skip SOI 0xFFD8
    while pos < n:
        if data[pos] != 0xFF:
            break
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1

        if marker == 0xD9 or marker == 0xDA:  # EOI or SOS
            break
        if marker == 0x01 or (0xD0 <= marker <= 0xD8):
            continue
        if pos + 2 > n:
            break
        (seg_len,) = struct.unpack_from(">H", data, pos)
        if seg_len < 2 or pos + seg_len > n:
            break
        payload = data[pos + 2 : pos + seg_len]
        pos += seg_len

        if marker == 0xE1 and info["exif_orientation"] is None:
            if payload.startswith(b"Exif\x00\x00"):
                orient = _parse_tiff_orientation(payload[6:])
                if orient is not None:
                    info["exif_orientation"] = orient
        elif marker in _JPEG_SOF_MARKERS and info["width"] is None and len(payload) >= 6:
            precision, height, width, components = struct.unpack_from(">BHHB", payload, 0)
            info["precision"] = int(precision)
            info["height"] = int(height)
            info["width"] = int(width)
            info["components"] = int(components)
    return info


def _parse_png(data: bytes) -> dict[str, Any]:
    """Parse PNG IHDR metadata and optional eXIf chunk orientation."""
    info: dict[str, Any] = {
        "format": "png",
        "width": None,
        "height": None,
        "bit_depth": None,
        "color_type": None,
        "compression": None,
        "filter_method": None,
        "interlace": None,
        "exif_orientation": None,
    }
    n = len(data)
    pos = 8
    while pos + 12 <= n:
        (chunk_len,) = struct.unpack_from(">I", data, pos)
        chunk_type = data[pos + 4 : pos + 8]
        chunk_start = pos + 8
        chunk_end = chunk_start + chunk_len
        if chunk_end + 4 > n:
            break
        chunk_data = data[chunk_start:chunk_end]
        if chunk_type == b"IHDR" and chunk_len == 13 and info["width"] is None:
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack_from(
                ">IIBBBBB", chunk_data, 0
            )
            info["width"] = int(width)
            info["height"] = int(height)
            info["bit_depth"] = int(bit_depth)
            info["color_type"] = int(color_type)
            info["compression"] = int(comp)
            info["filter_method"] = int(filt)
            info["interlace"] = int(interlace)
        elif chunk_type == b"eXIf" and info["exif_orientation"] is None:
            orient = _parse_tiff_orientation(chunk_data)
            if orient is not None:
                info["exif_orientation"] = orient
        elif chunk_type == b"IEND":
            break
        pos = chunk_end + 4
    return info


def _parse_bmp(data: bytes) -> dict[str, Any]:
    """Parse BMP dimensions, bit depth, and scanline direction."""
    info: dict[str, Any] = {
        "format": "bmp",
        "width": None,
        "height": None,
        "top_down": False,
        "bpp": None,
        "exif_orientation": None,
    }
    if len(data) < 26:
        return info
    (dib_size,) = struct.unpack_from("<I", data, 14)
    if dib_size == 12 and len(data) >= 26:
        width, height, _planes, bpp = struct.unpack_from("<HHHH", data, 18)
        info["width"] = int(width)
        info["height"] = int(height)
        info["bpp"] = int(bpp)
    elif dib_size >= 40 and len(data) >= 30:
        width, raw_height, _planes, bpp = struct.unpack_from("<iiHH", data, 18)
        info["width"] = int(width)
        info["height"] = int(abs(raw_height))
        info["top_down"] = bool(raw_height < 0)
        info["bpp"] = int(bpp)
    return info


def _parse_webp(data: bytes) -> dict[str, Any]:
    """Parse WebP (VP8, VP8L, VP8X) dimensions and optional EXIF chunk."""
    info: dict[str, Any] = {
        "format": "webp",
        "codec": None,
        "width": None,
        "height": None,
        "exif_orientation": None,
    }
    n = len(data)
    pos = 12
    while pos + 8 <= n:
        fourcc = data[pos : pos + 4]
        (chunk_size,) = struct.unpack_from("<I", data, pos + 4)
        payload_start = pos + 8
        payload_end = payload_start + chunk_size
        if payload_end > n:
            break
        payload = data[payload_start:payload_end]

        if fourcc == b"VP8X" and len(payload) >= 10 and info["width"] is None:
            info["codec"] = "VP8X"
            w_minus_1 = payload[4] | (payload[5] << 8) | (payload[6] << 16)
            h_minus_1 = payload[7] | (payload[8] << 8) | (payload[9] << 16)
            info["width"] = int(w_minus_1 + 1)
            info["height"] = int(h_minus_1 + 1)
        elif fourcc == b"VP8 " and len(payload) >= 10 and info["width"] is None:
            info["codec"] = "VP8"
            if payload[3:6] == b"\x9d\x01\x2a":
                raw_w, raw_h = struct.unpack_from("<HH", payload, 6)
                info["width"] = int(raw_w & 0x3FFF)
                info["height"] = int(raw_h & 0x3FFF)
        elif fourcc == b"VP8L" and len(payload) >= 5 and info["width"] is None:
            info["codec"] = "VP8L"
            if payload[0] == 0x2F:
                (bits,) = struct.unpack_from("<I", payload, 1)
                info["width"] = int((bits & 0x3FFF) + 1)
                info["height"] = int(((bits >> 14) & 0x3FFF) + 1)
        elif fourcc == b"EXIF" and info["exif_orientation"] is None:
            tiff = payload[6:] if payload.startswith(b"Exif\x00\x00") else payload
            orient = _parse_tiff_orientation(tiff)
            if orient is not None:
                info["exif_orientation"] = orient

        pos = payload_end + (chunk_size & 1)
    return info


def parse_image_header(data: bytes) -> dict[str, Any]:
    """Parse JPEG, PNG, BMP, or WebP headers + EXIF Orientation using pure stdlib."""
    if len(data) >= 2 and data[0:2] == b"\xff\xd8":
        return _parse_jpeg(data)
    if len(data) >= 8 and data[0:8] == _PNG_MAGIC:
        return _parse_png(data)
    if len(data) >= 2 and data[0:2] == b"BM":
        return _parse_bmp(data)
    if len(data) >= 12 and data[0:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _parse_webp(data)
    return {
        "format": "unknown",
        "width": None,
        "height": None,
        "exif_orientation": None,
        "magic_hex": data[:8].hex(),
    }


def _parse_audio_header(data: bytes) -> dict[str, Any]:
    if len(data) >= 12 and data[0:4] == b"RIFF" and data[8:12] == b"WAVE":
        info: dict[str, Any] = {
            "format": "wav",
            "audio_format": None,
            "channels": None,
            "sample_rate": None,
            "bits_per_sample": None,
        }
        pos = 12
        n = len(data)
        while pos + 8 <= n:
            chunk_id = data[pos : pos + 4]
            (chunk_size,) = struct.unpack_from("<I", data, pos + 4)
            start = pos + 8
            end = start + chunk_size
            if end > n:
                break
            if chunk_id == b"fmt " and chunk_size >= 16:
                fmt_code, channels, sample_rate, _byte_rate, _align, bps = struct.unpack_from(
                    "<HHIIHH", data, start
                )
                info["audio_format"] = int(fmt_code)
                info["channels"] = int(channels)
                info["sample_rate"] = int(sample_rate)
                info["bits_per_sample"] = int(bps)
                break
            pos = end + (chunk_size & 1)
        return info
    if len(data) >= 42 and data[0:4] == b"fLaC" and (data[4] & 0x7F) == 0:
        # FLAC STREAMINFO metadata block
        packed = int.from_bytes(data[18:26], "big")
        sample_rate = (packed >> 44) & 0xFFFFF
        channels = ((packed >> 41) & 0x7) + 1
        bits_per_sample = ((packed >> 36) & 0x1F) + 1
        total_samples = packed & 0xFFFFFFFFF
        return {
            "format": "flac",
            "channels": int(channels),
            "sample_rate": int(sample_rate),
            "bits_per_sample": int(bits_per_sample),
            "total_samples": int(total_samples),
        }
    return {"format": "unknown", "magic_hex": data[:8].hex()}


def _parse_mesh_header(data: bytes) -> dict[str, Any]:
    if len(data) >= 12 and data[0:4] == b"glTF":
        version, length = struct.unpack_from("<II", data, 4)
        return {"format": "glb", "gltf_version": int(version), "declared_length": int(length)}
    if data.startswith(b"ply\n") or data.startswith(b"ply\r\n"):
        end_idx = data.find(b"end_header")
        header_bytes = data[: end_idx + 10] if end_idx != -1 else data[:512]
        return {"format": "ply", "header_sha256": sha256_bytes(header_bytes)}
    if len(data) >= 84:
        (tri_count,) = struct.unpack_from("<I", data, 80)
        if 84 + tri_count * 50 == len(data):
            return {"format": "stl_binary", "triangle_count": int(tri_count)}
    if data.lstrip().startswith(b"solid"):
        return {"format": "stl_ascii", "line_count": data.count(b"\n")}
    try:
        text = data.decode("utf-8")
        v_count = 0
        f_count = 0
        for line in text.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("v "):
                v_count += 1
            elif stripped.startswith("f "):
                f_count += 1
        if v_count > 0 or f_count > 0:
            return {"format": "obj", "vertex_count": v_count, "face_count": f_count}
    except UnicodeDecodeError:
        pass
    return {"format": "unknown", "magic_hex": data[:8].hex()}


def _parse_text_header(data: bytes) -> dict[str, Any]:
    try:
        text = data.decode("utf-8", errors="strict")
        utf8_valid = True
        char_count = len(text)
    except UnicodeDecodeError:
        utf8_valid = False
        char_count = None
    crlf = data.count(b"\r\n")
    lf_only = data.count(b"\n") - crlf
    if crlf > 0 and lf_only > 0:
        newline_style = "mixed"
    elif crlf > 0:
        newline_style = "crlf"
    elif lf_only > 0:
        newline_style = "lf"
    else:
        newline_style = "none"
    return {
        "utf8_valid": utf8_valid,
        "char_count": char_count,
        "line_count": data.count(b"\n"),
        "newline_style": newline_style,
    }


def extract_structural_info(data: bytes, modality: str) -> dict[str, Any]:
    """Extract modality-specific structural metadata without third-party dependencies."""
    if modality not in ALLOWED_MODALITIES:
        raise ValueError(f"unsupported modality {modality!r}; expected one of {ALLOWED_MODALITIES}")
    info: dict[str, Any] = {
        "modality": modality,
        "byte_size": len(data),
    }
    if modality == "image":
        info.update(parse_image_header(data))
    elif modality == "audio":
        info.update(_parse_audio_header(data))
    elif modality == "mesh":
        info.update(_parse_mesh_header(data))
    elif modality == "text":
        info.update(_parse_text_header(data))
    else:
        info["magic_hex"] = data[:8].hex()
    return info


def fingerprint_blob_bytes(data: bytes, modality: str) -> tuple[str, str, dict[str, Any]]:
    """Return (blob_sha256, structural_fingerprint, structural_info) for raw bytes."""
    blob_hash = sha256_bytes(data)
    structural_info = extract_structural_info(data, modality)
    structural_fp = canonical_json_sha256(structural_info)
    return blob_hash, structural_fp, structural_info


def fingerprint_blob_file(path: str | Path, modality: str) -> tuple[str, str, dict[str, Any]]:
    """Read a blob from disk and return (blob_sha256, structural_fingerprint, structural_info)."""
    data = Path(path).read_bytes()
    return fingerprint_blob_bytes(data, modality)
