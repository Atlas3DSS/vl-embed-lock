"""Pure-stdlib synthetic binary fixture builders for adversarial tests."""

from __future__ import annotations

import math
import struct
import zlib


def unit_vec(values: list[float]) -> list[float]:
    """Return an L2-normalized copy of ``values``."""
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def make_tiff_orientation(orientation: int, endian: str = "II") -> bytes:
    """Build a minimal valid TIFF block with IFD0 Orientation tag 0x0112."""
    fmt = "<" if endian == "II" else ">"
    header = endian.encode("ascii") + struct.pack(f"{fmt}HI", 42, 8)
    # 1 IFD entry: tag=0x0112, type=3 (SHORT), count=1, orientation padded
    val_field = struct.pack(f"{fmt}HH", orientation, 0)
    ifd = (
        struct.pack(f"{fmt}H", 1)
        + struct.pack(f"{fmt}HHI", 0x0112, 3, 1)
        + val_field
    )
    next_ifd = struct.pack(f"{fmt}I", 0)
    return header + ifd + next_ifd


def make_jpeg(
    width: int = 64,
    height: int = 48,
    *,
    orientation: int | None = 1,
    endian: str = "II",
    precision: int = 8,
    components: int = 3,
    payload: bytes = b"\x11\x22\x33\x44",
) -> bytes:
    """Build a minimal JPEG stream with optional EXIF orientation and SOF0."""
    chunks = [b"\xff\xd8"]  # SOI
    if orientation is not None:
        exif_payload = b"Exif\x00\x00" + make_tiff_orientation(
            orientation, endian=endian
        )
        chunks.append(
            b"\xff\xe1" + struct.pack(">H", len(exif_payload) + 2)
            + exif_payload
        )
    # SOF0 (0xFFC0): precision(1), height(2), width(2), components(1)
    sof_body = struct.pack(">BHHB", precision, height, width, components) + (
        b"\x01\x11\x00" * components
    )
    chunks.append(
        b"\xff\xc0" + struct.pack(">H", len(sof_body) + 2) + sof_body
    )
    # SOS + raw payload + EOI
    sos_body = b"\x01\x01\x00\x00\x3f\x00"
    chunks.append(
        b"\xff\xda" + struct.pack(">H", len(sos_body) + 2) + sos_body
    )
    chunks.append(payload)
    chunks.append(b"\xff\xd9")
    return b"".join(chunks)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    """Pack a single PNG chunk with big-endian length and CRC32 trailer."""
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return (
        struct.pack(">I", len(data))
        + chunk_type
        + data
        + struct.pack(">I", crc)
    )


def make_png(
    width: int = 32,
    height: int = 24,
    *,
    bit_depth: int = 8,
    color_type: int = 2,
    exif_orientation: int | None = None,
    payload: bytes = b"pixel-data",
) -> bytes:
    """Build a minimal PNG stream with IHDR, optional eXIf, IDAT, and IEND."""
    ihdr = struct.pack(
        ">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0
    )
    parts = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", ihdr)]
    if exif_orientation is not None:
        exif = make_tiff_orientation(exif_orientation, endian="II")
        parts.append(_png_chunk(b"eXIf", exif))
    parts.append(_png_chunk(b"IDAT", zlib.compress(payload)))
    parts.append(_png_chunk(b"IEND", b""))
    return b"".join(parts)


def make_bmp(
    width: int = 16,
    height: int = 12,
    *,
    bpp: int = 24,
    top_down: bool = False,
) -> bytes:
    """Build a minimal valid BMP byte stream with BITMAPINFOHEADER."""
    signed_h = -height if top_down else height
    dib = struct.pack(
        "<IiiHHIIiiII", 40, width, signed_h, 1, bpp, 0, 0, 2835, 2835, 0, 0
    )
    pixel_bytes = b"\x00" * 16
    file_size = 14 + len(dib) + len(pixel_bytes)
    file_header = b"BM" + struct.pack("<IHHI", file_size, 0, 0, 14 + len(dib))
    return file_header + dib + pixel_bytes


def make_webp(
    width: int = 100,
    height: int = 80,
    *,
    codec: str = "VP8L",
    exif_orientation: int | None = None,
) -> bytes:
    """Build a minimal valid WebP (VP8, VP8L, or VP8X+EXIF) byte stream."""
    chunks: list[bytes] = []
    if codec == "VP8L":
        bits = ((width - 1) & 0x3FFF) | (((height - 1) & 0x3FFF) << 14)
        payload = bytes([0x2F]) + struct.pack("<I", bits) + b"\x00\x00\x00"
        chunks.append(b"VP8L" + struct.pack("<I", len(payload)) + payload)
    elif codec == "VP8":
        payload = b"\x00\x00\x00\x9d\x01\x2a" + struct.pack(
            "<HH", width, height
        )
        chunks.append(b"VP8 " + struct.pack("<I", len(payload)) + payload)
    elif codec == "VP8X":
        flags = 0x08 if exif_orientation is not None else 0x00
        w_m1 = width - 1
        h_m1 = height - 1
        payload = bytes(
            [
                flags,
                0,
                0,
                0,
                w_m1 & 0xFF,
                (w_m1 >> 8) & 0xFF,
                (w_m1 >> 16) & 0xFF,
                h_m1 & 0xFF,
                (h_m1 >> 8) & 0xFF,
                (h_m1 >> 16) & 0xFF,
            ]
        )
        chunks.append(b"VP8X" + struct.pack("<I", len(payload)) + payload)
        if exif_orientation is not None:
            exif_bytes = make_tiff_orientation(exif_orientation, endian="MM")
            pad = b"\x00" if (len(exif_bytes) & 1) else b""
            chunks.append(
                b"EXIF" + struct.pack("<I", len(exif_bytes)) + exif_bytes + pad
            )
    else:
        raise ValueError(codec)
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def make_wav(
    channels: int = 1,
    sample_rate: int = 16000,
    bits_per_sample: int = 16,
) -> bytes:
    """Build a minimal PCM RIFF/WAVE audio fixture."""
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    fmt = struct.pack(
        "<HHIIHH",
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
    )
    data = b"\x00\x00" * 16
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


def make_stl_binary(triangles: int = 2) -> bytes:
    """Build a minimal binary STL mesh fixture with ``triangles`` facets."""
    header = b"binary-stl-fixture".ljust(80, b"\x00")
    return header + struct.pack("<I", triangles) + (b"\x00" * 50 * triangles)
