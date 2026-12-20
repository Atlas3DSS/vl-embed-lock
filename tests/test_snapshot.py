"""Adversarial tests for commit-or-keep snapshots and pure-stdlib .npy I/O."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from _fixtures import make_jpeg, unit_vec
from vl_embed_lock.canonical import sha256_file
from vl_embed_lock.ledger import EmbedderFingerprint, EmbedLedger
from vl_embed_lock.npy_io import (
    NPY_MAGIC,
    NpyFormatError,
    encode_npy_v1_f32_bytes,
    pack_f32_vector,
    parse_npy_bytes,
    read_npy_f32_rows,
    unpack_f32_vector,
)
from vl_embed_lock.snapshot import (
    SnapshotError,
    export_snapshot,
    rollback_snapshot,
    verify_snapshot,
)


def _fp(rev: str = "rev-1") -> EmbedderFingerprint:
    """Return a standard 4D L2 embedder fingerprint for snapshot tests."""
    return EmbedderFingerprint(
        model_id="snap-enc",
        model_revision=rev,
        preprocess_sha256="2" * 64,
        dtype="float32",
        dim=4,
        norm_mode="l2",
        device_arch="cpu",
    )


class TestSnapshotsAndNpy(unittest.TestCase):
    """Test commit-or-keep snapshots, rollback, .npy v1.0, and determinism."""

    def setUp(self) -> None:
        """Create temporary workspace, export directory, and ledger."""
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.out = self.root / "exports"
        self.ledger = EmbedLedger(self.root / "embed.sqlite")
        self.ledger.init()
        self.fp_id = self.ledger.register_embedder(_fp("rev-1"))

    def tearDown(self) -> None:
        """Remove temporary test directory."""
        self._tmp.cleanup()

    def _seed(self) -> None:
        """Write and ingest three JPEG images with distinct vectors."""
        rows = [
            (
                "img1.jpg",
                b"one",
                [1.0, 0.0, 0.0, 0.0],
                {"id": 1, "tag": "alpha"},
            ),
            (
                "img2.jpg",
                b"two",
                [0.0, 1.0, 0.0, 0.0],
                {"id": 2, "tag": "beta"},
            ),
            (
                "img3.jpg",
                b"three",
                [0.0, 0.0, 1.0, 0.0],
                {"id": 3, "tag": "gamma"},
            ),
        ]
        for name, payload, vec, meta in rows:
            p = self.assets / name
            p.write_bytes(make_jpeg(32, 32, orientation=1, payload=payload))
            self.ledger.ingest(
                blob_path=p,
                modality="image",
                metadata=meta,
                embedder_fingerprint_id=self.fp_id,
                vector=unit_vec(vec),
                source_path=name,
            )

    def test_pure_stdlib_npy_v1_header_and_numpy_interop(self) -> None:
        """Verify stdlib .npy v1.0 framing, 64-byte alignment, and NumPy."""
        v0, _ = pack_f32_vector([0.6, 0.8, 0.0, 0.0])
        v1, _ = pack_f32_vector([0.0, 0.0, 0.6, 0.8])
        raw = encode_npy_v1_f32_bytes([v0, v1], 4)

        self.assertEqual(raw[:6], NPY_MAGIC)
        self.assertEqual(raw[6:8], b"\x01\x00")
        (hlen,) = struct.unpack_from("<H", raw, 8)
        self.assertEqual((10 + hlen) % 64, 0)

        header, body = parse_npy_bytes(raw)
        self.assertEqual(header["descr"], "<f4")
        self.assertFalse(header["fortran_order"])
        self.assertEqual(header["shape"], (2, 4))
        self.assertEqual(len(body), 2 * 4 * 4)

        npy_path = self.root / "test.npy"
        npy_path.write_bytes(raw)
        shape, rows = read_npy_f32_rows(npy_path)
        self.assertEqual(shape, (2, 4))
        self.assertAlmostEqual(unpack_f32_vector(rows[0])[0], 0.6, places=6)
        self.assertAlmostEqual(unpack_f32_vector(rows[1])[3], 0.8, places=6)

        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            return
        loaded = np.load(npy_path, allow_pickle=False)
        self.assertEqual(loaded.shape, (2, 4))
        self.assertEqual(loaded.dtype, np.dtype("<f4"))
        self.assertAlmostEqual(float(loaded[0, 0]), 0.6, places=6)
        self.assertAlmostEqual(float(loaded[1, 3]), 0.8, places=6)

    def test_npy_reader_rejects_corrupt_files(self) -> None:
        """Verify malformed magic, Fortran order, and truncation fail."""
        with self.assertRaises(NpyFormatError):
            parse_npy_bytes(b"NOT_NPY")
        hdr = (
            b"{'descr': '<f4', 'fortran_order': True, 'shape': (1, 1)}\n"
        ).ljust(54, b" ")
        bad_fortran = NPY_MAGIC + b"\x01\x00" + struct.pack("<H", 54) + hdr
        with self.assertRaises(NpyFormatError):
            parse_npy_bytes(bad_fortran)
        v0, _ = pack_f32_vector([1.0, 0.0, 0.0, 0.0])
        truncated = encode_npy_v1_f32_bytes([v0], 4)[:-1]
        with self.assertRaises(NpyFormatError):
            parse_npy_bytes(truncated)

    def test_export_and_verify_snapshot_clean(self) -> None:
        """Verify clean snapshot export passes end-to-end verification."""
        self._seed()
        res = export_snapshot(
            self.ledger.path, self.out, check_workspace_dir=self.assets
        )
        self.assertEqual(res.row_count, 3)
        self.assertEqual(res.vector_dim, 4)
        ver = verify_snapshot(self.out / "current")
        self.assertTrue(ver.passed)
        self.assertEqual(ver.snapshot_sha256, res.snapshot_sha256)

    def test_verify_snapshot_catches_tampering(self) -> None:
        """Verify single-byte tamper in embeddings.npy flags CHAIN_TAMPER."""
        self._seed()
        res = export_snapshot(self.ledger.path, self.out)
        snap = Path(res.snapshot_dir)

        # Flip one byte in embeddings.npy
        npy_path = snap / "embeddings.npy"
        orig = npy_path.read_bytes()
        tampered = orig[:-1] + bytes([orig[-1] ^ 0xFF])
        npy_path.write_bytes(tampered)
        ver = verify_snapshot(snap)
        self.assertFalse(ver.passed)
        self.assertIn("CHAIN_TAMPER", ver.codes)

    def test_refuses_mixed_fingerprint_export_unless_explicit(self) -> None:
        """Verify mixed-space export fails unless fingerprint is explicit."""
        self._seed()
        fp2 = self.ledger.register_embedder(_fp("rev-2"))
        self.ledger.ingest(
            blob_bytes=make_jpeg(32, 32, orientation=1, payload=b"four"),
            modality="image",
            metadata={"id": 4, "tag": "delta"},
            embedder_fingerprint_id=fp2,
            vector=unit_vec([0.0, 0.0, 0.0, 1.0]),
            source_path="img4.jpg",
        )
        with self.assertRaises(SnapshotError) as ctx:
            export_snapshot(self.ledger.path, self.out)
        self.assertEqual(ctx.exception.code, "EMBEDDER_FINGERPRINT_MISMATCH")

        res = export_snapshot(self.ledger.path, self.out, fingerprint=fp2)
        self.assertEqual(res.row_count, 1)
        self.assertEqual(res.embedder_fingerprint_id, fp2)
        self.assertTrue(verify_snapshot(self.out / "current").passed)

    def test_commit_or_keep_preserves_verified_current_on_failed_rebuild(
        self,
    ) -> None:
        """Verify failed rebuild leaves verified current symlink untouched."""
        self._seed()
        res1 = export_snapshot(
            self.ledger.path, self.out, check_workspace_dir=self.assets
        )
        current_before = os.readlink(self.out / "current")

        # Silent EXIF flip on disk -> rebuild MUST fail and keep current
        (self.assets / "img1.jpg").write_bytes(
            make_jpeg(32, 32, orientation=6, payload=b"one")
        )
        with self.assertRaises(SnapshotError):
            export_snapshot(
                self.ledger.path, self.out, check_workspace_dir=self.assets
            )

        self.assertEqual(os.readlink(self.out / "current"), current_before)
        ver = verify_snapshot(self.out / "current")
        self.assertTrue(ver.passed)
        self.assertEqual(ver.snapshot_sha256, res1.snapshot_sha256)
        # Ensure zero staging directories leaked
        staging_leftovers = [
            p for p in self.out.iterdir() if p.name.startswith(".staging-")
        ]
        self.assertEqual(staging_leftovers, [])

    def test_rollback_snapshot_restores_previous_and_refuses_corrupt_target(
        self,
    ) -> None:
        """Verify rollback restores previous snapshot and rejects corrupt."""
        self._seed()
        res1 = export_snapshot(self.ledger.path, self.out, snapshot_name="v1")

        p4 = self.assets / "img4.jpg"
        p4.write_bytes(make_jpeg(32, 32, orientation=1, payload=b"four"))
        self.ledger.ingest(
            blob_path=p4,
            modality="image",
            metadata={"id": 4, "tag": "delta"},
            embedder_fingerprint_id=self.fp_id,
            vector=unit_vec([0.0, 0.0, 0.0, 1.0]),
            source_path="img4.jpg",
        )
        res2 = export_snapshot(self.ledger.path, self.out, snapshot_name="v2")
        self.assertEqual(
            verify_snapshot(self.out / "current").snapshot_sha256,
            res2.snapshot_sha256,
        )

        rb = rollback_snapshot(self.out)
        self.assertEqual(rb["snapshot_sha256"], res1.snapshot_sha256)
        self.assertEqual(
            verify_snapshot(self.out / "current").snapshot_sha256,
            res1.snapshot_sha256,
        )

        # Corrupt v2 and verify rollback refuses it
        (Path(res2.snapshot_dir) / "manifest.json").write_text(
            "{}", encoding="utf-8"
        )
        with self.assertRaises(SnapshotError):
            rollback_snapshot(self.out, target_snapshot="v2")
        # Current must still point to verified v1
        self.assertEqual(
            verify_snapshot(self.out / "current").snapshot_sha256,
            res1.snapshot_sha256,
        )

    def test_cross_pythonhashseed_byte_exact_snapshot_export(self) -> None:
        """Verify snapshot files are byte-identical across PYTHONHASHSEED."""
        self._seed()
        repo_root = Path(__file__).resolve().parent.parent
        out_1 = self.root / "seed1"
        out_999 = self.root / "seed999"

        script = (
            "import sys; from vl_embed_lock.snapshot import export_snapshot; "
            "export_snapshot(sys.argv[1], sys.argv[2])"
        )
        for seed, out_dir in (("1", out_1), ("999", out_999)):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed
            env["PYTHONPATH"] = str(repo_root)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-W",
                    "error",
                    "-c",
                    script,
                    str(self.ledger.path),
                    str(out_dir),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        names = (
            "embeddings.npy",
            "aligned_rows.jsonl",
            "manifest.json",
            "SHA256SUMS.txt",
        )
        for fname in names:
            sha1, _ = sha256_file(out_1 / "current" / fname)
            sha999, _ = sha256_file(out_999 / "current" / fname)
            self.assertEqual(
                sha1,
                sha999,
                msg=f"hash mismatch on {fname} across PYTHONHASHSEED",
            )

    def test_empty_ledger_refuses_export_and_extra_sums_entry_caught(
        self,
    ) -> None:
        """Verify empty ledger export fails and rogue SHA256SUMS fail."""
        with self.assertRaises(SnapshotError) as ctx:
            export_snapshot(self.ledger.path, self.out)
        self.assertEqual(ctx.exception.code, "EMPTY_LEDGER")

        self._seed()
        res = export_snapshot(self.ledger.path, self.out)
        snap = Path(res.snapshot_dir)
        sums = snap / "SHA256SUMS.txt"
        sums.write_text(
            sums.read_text("utf-8") + ("0" * 64) + "  rogue.txt\n",
            encoding="utf-8",
        )
        ver = verify_snapshot(snap)
        self.assertFalse(ver.passed)
        self.assertIn("CHAIN_TAMPER", ver.codes)

    def test_pure_stdlib_end_to_end_with_numpy_blocked(self) -> None:
        """Verify full workflow runs cleanly with numpy import blocked."""
        self._seed()
        repo_root = Path(__file__).resolve().parent.parent
        out_dir = self.root / "no_numpy_out"
        script = (
            "import builtins, sys\n"
            "orig_import = builtins.__import__\n"
            "def block_np(name, *a, **kw):\n"
            "    if name == 'numpy' or name.startswith('numpy.'):\n"
            "        raise ImportError('numpy blocked for stdlib proof')\n"
            "    return orig_import(name, *a, **kw)\n"
            "builtins.__import__ = block_np\n"
            "from vl_embed_lock import (\n"
            "    verify_ledger,\n"
            "    export_snapshot,\n"
            "    verify_snapshot,\n"
            "    query_ledger,\n"
            ")\n"
            "assert verify_ledger(sys.argv[1]).passed\n"
            "res = export_snapshot(sys.argv[1], sys.argv[2])\n"
            "assert verify_snapshot(res.snapshot_dir).passed\n"
            "q = query_ledger(\n"
            "    sys.argv[1], [1.0, 0.0, 0.0, 0.0], filters={'tag': 'alpha'}\n"
            ")\n"
            "assert len(q.hits) == 1 and q.hits[0].source_path == 'img1.jpg'\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-c",
                script,
                str(self.ledger.path),
                str(out_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
