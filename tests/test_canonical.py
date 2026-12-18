"""Adversarial tests for canonical hashing, strict RFC-8259 JSON, and binary headers."""

from __future__ import annotations

import unittest

from vl_embed_lock.canonical import (
    CanonicalJSONError,
    canonical_json_bytes,
    canonical_json_dumps,
    extract_structural_info,
    fingerprint_blob_bytes,
    parse_image_header,
    strict_json_loads,
)

from _fixtures import make_bmp, make_jpeg, make_png, make_stl_binary, make_wav, make_webp


class TestCanonicalHeadersAndJSON(unittest.TestCase):
    def test_jpeg_exif_orientation_little_endian_ii(self) -> None:
        img1 = make_jpeg(640, 480, orientation=1, endian="II")
        img6 = make_jpeg(640, 480, orientation=6, endian="II")
        h1 = parse_image_header(img1)
        h6 = parse_image_header(img6)
        self.assertEqual(h1["format"], "jpeg")
        self.assertEqual((h1["width"], h1["height"]), (640, 480))
        self.assertEqual(h1["exif_orientation"], 1)
        self.assertEqual(h6["exif_orientation"], 6)
        _, sfp1, _ = fingerprint_blob_bytes(img1, "image")
        _, sfp6, _ = fingerprint_blob_bytes(img6, "image")
        self.assertNotEqual(sfp1, sfp6)

    def test_jpeg_exif_orientation_big_endian_mm(self) -> None:
        img1 = make_jpeg(320, 240, orientation=1, endian="MM")
        img8 = make_jpeg(320, 240, orientation=8, endian="MM")
        self.assertEqual(parse_image_header(img1)["exif_orientation"], 1)
        self.assertEqual(parse_image_header(img8)["exif_orientation"], 8)

    def test_jpeg_missing_exif_vs_orientation_one_distinct(self) -> None:
        no_exif = make_jpeg(100, 100, orientation=None)
        orient1 = make_jpeg(100, 100, orientation=1)
        self.assertIsNone(parse_image_header(no_exif)["exif_orientation"])
        self.assertEqual(parse_image_header(orient1)["exif_orientation"], 1)
        _, sfp_none, _ = fingerprint_blob_bytes(no_exif, "image")
        _, sfp_one, _ = fingerprint_blob_bytes(orient1, "image")
        self.assertNotEqual(sfp_none, sfp_one)

    def test_png_ihdr_and_exif_chunk(self) -> None:
        png_a = make_png(128, 64, bit_depth=8, color_type=2, exif_orientation=1)
        png_b = make_png(128, 64, bit_depth=16, color_type=6, exif_orientation=6)
        ha = parse_image_header(png_a)
        hb = parse_image_header(png_b)
        self.assertEqual((ha["width"], ha["height"], ha["bit_depth"], ha["color_type"]), (128, 64, 8, 2))
        self.assertEqual(ha["exif_orientation"], 1)
        self.assertEqual((hb["bit_depth"], hb["color_type"], hb["exif_orientation"]), (16, 6, 6))

    def test_bmp_dimensions_and_top_down_flip(self) -> None:
        b_up = make_bmp(40, 30, bpp=24, top_down=False)
        b_dn = make_bmp(40, 30, bpp=24, top_down=True)
        hu = parse_image_header(b_up)
        hd = parse_image_header(b_dn)
        self.assertEqual((hu["width"], hu["height"], hu["top_down"]), (40, 30, False))
        self.assertEqual((hd["width"], hd["height"], hd["top_down"]), (40, 30, True))
        self.assertNotEqual(fingerprint_blob_bytes(b_up, "image")[1], fingerprint_blob_bytes(b_dn, "image")[1])

    def test_webp_vp8_vp8l_and_vp8x_exif(self) -> None:
        h_vp8 = parse_image_header(make_webp(200, 150, codec="VP8"))
        h_vp8l = parse_image_header(make_webp(300, 250, codec="VP8L"))
        h_vp8x = parse_image_header(make_webp(400, 300, codec="VP8X", exif_orientation=6))
        self.assertEqual((h_vp8["codec"], h_vp8["width"], h_vp8["height"]), ("VP8", 200, 150))
        self.assertEqual((h_vp8l["codec"], h_vp8l["width"], h_vp8l["height"]), ("VP8L", 300, 250))
        self.assertEqual(
            (h_vp8x["codec"], h_vp8x["width"], h_vp8x["height"], h_vp8x["exif_orientation"]),
            ("VP8X", 400, 300, 6),
        )

    def test_non_image_modalities_fingerprinting(self) -> None:
        wav_info = extract_structural_info(make_wav(2, 44100, 16), "audio")
        self.assertEqual((wav_info["format"], wav_info["channels"], wav_info["sample_rate"]), ("wav", 2, 44100))

        stl_info = extract_structural_info(make_stl_binary(5), "mesh")
        self.assertEqual((stl_info["format"], stl_info["triangle_count"]), ("stl_binary", 5))

        obj_info = extract_structural_info(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", "mesh")
        self.assertEqual((obj_info["format"], obj_info["vertex_count"], obj_info["face_count"]), ("obj", 3, 1))

        txt_lf = extract_structural_info(b"a\nb\n", "text")
        txt_crlf = extract_structural_info(b"a\r\nb\r\n", "text")
        self.assertEqual(txt_lf["newline_style"], "lf")
        self.assertEqual(txt_crlf["newline_style"], "crlf")

        bin_info = extract_structural_info(b"\xde\xad\xbe\xef", "binary")
        self.assertEqual(bin_info["magic_hex"], "deadbeef")

    def test_strict_json_rejects_duplicate_keys(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            strict_json_loads('{"a": 1, "a": 2}')
        with self.assertRaises(CanonicalJSONError):
            strict_json_loads('{"nested": {"k": 1, "k": 1}}')

    def test_strict_json_rejects_nan_and_infinity(self) -> None:
        for bad in ("NaN", "Infinity", "-Infinity", '{"x": NaN}', '{"x": Infinity}'):
            with self.assertRaises(CanonicalJSONError):
                strict_json_loads(bad)
        for bad_obj in ({"x": float("nan")}, {"x": float("inf")}, {"x": float("-inf")}):
            with self.assertRaises(CanonicalJSONError):
                canonical_json_dumps(bad_obj)

    def test_strict_json_rejects_negative_zero(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            strict_json_loads('{"z": -0.0}')
        with self.assertRaises(CanonicalJSONError):
            strict_json_loads('{"z": -0}')
        with self.assertRaises(CanonicalJSONError):
            canonical_json_dumps({"z": -0.0})
        # Positive zero is valid
        self.assertEqual(canonical_json_dumps({"z": 0.0}), '{"z":0.0}')

    def test_strict_json_rejects_lone_surrogates(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            strict_json_loads(r'"\ud800"')
        with self.assertRaises(CanonicalJSONError):
            strict_json_loads(r'{"\udfff": 1}')
        with self.assertRaises(CanonicalJSONError):
            canonical_json_dumps({"s": "\ud800"})

    def test_strict_json_rejects_non_string_keys_and_unsupported_types(self) -> None:
        with self.assertRaises(CanonicalJSONError):
            canonical_json_dumps({1: "a"})  # type: ignore[dict-item]
        with self.assertRaises(CanonicalJSONError):
            canonical_json_dumps({"s": {1, 2}})  # type: ignore[dict-item]

    def test_canonical_json_deterministic_key_order(self) -> None:
        a = canonical_json_bytes({"z": 1, "a": {"y": 2, "b": 3}})
        b = canonical_json_bytes({"a": {"b": 3, "y": 2}, "z": 1})
        self.assertEqual(a, b)
        self.assertEqual(a, b'{"a":{"b":3,"y":2},"z":1}')


if __name__ == "__main__":
    unittest.main()
