"""Adversarial tests for the 0.1s drift, corruption, and alignment bisector."""

from __future__ import annotations

import math
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from _fixtures import make_jpeg, make_png, unit_vec
from vl_embed_lock.audit import (
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_UNALIGNED,
    audit_workspace,
    diff_snapshots,
    verify_ledger,
)
from vl_embed_lock.canonical import sha256_bytes
from vl_embed_lock.ledger import (
    GENESIS_HASH,
    EmbedderFingerprint,
    EmbedLedger,
    compute_receipt_hash,
)
from vl_embed_lock.snapshot import export_snapshot


def _fp(revision: str = "rev-1", dim: int = 4) -> EmbedderFingerprint:
    """Return an L2 embedder fingerprint for audit bisector tests."""
    return EmbedderFingerprint(
        model_id="enc-v1",
        model_revision=revision,
        preprocess_sha256="1" * 64,
        dtype="float32",
        dim=dim,
        norm_mode="l2",
        device_arch="cpu",
    )


def _drop_all_triggers(db_path: Path) -> None:
    """Drop all SQLite triggers directly to simulate adversarial tampering."""
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger';"
        ).fetchall()
        names = [r[0] for r in rows]
        for n in names:
            conn.execute(f"DROP TRIGGER {n};")
        conn.commit()
    finally:
        conn.close()


def _rechain_all_receipts(db_path: Path) -> None:
    """Recompute all receipt hashes after tampering to test deeper checks."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM receipts ORDER BY seq ASC;"
        ).fetchall()
        prev = GENESIS_HASH
        for row in rows:
            vsha = sha256_bytes(bytes(row["vector_blob"]))
            eh = compute_receipt_hash(
                seq=int(row["seq"]),
                prev_hash=prev,
                blob_sha256=str(row["blob_sha256"]),
                structural_fingerprint=str(row["structural_fingerprint"]),
                metadata_sha256=str(row["metadata_sha256"]),
                embedder_fingerprint_id=str(row["embedder_fingerprint_id"]),
                vector_sha256=vsha,
                vector_dim=int(row["vector_dim"]),
                source_path=str(row["source_path"]),
            )
            conn.execute(
                "UPDATE receipts SET prev_hash=?, entry_hash=?, "
                "receipt_id=?, vector_sha256=? WHERE seq=?;",
                (prev, eh, eh, vsha, int(row["seq"])),
            )
            prev = eh
        conn.commit()
    finally:
        conn.close()


class TestAuditBisector(unittest.TestCase):
    """Test ledger verification, workspace drift audits, and snapshot diffs."""

    def setUp(self) -> None:
        """Create temporary asset root and initialized ledger."""
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.ledger = EmbedLedger(self.root / "embed.sqlite")
        self.ledger.init()
        self.fp_id = self.ledger.register_embedder(_fp("rev-1"))

    def tearDown(self) -> None:
        """Remove temporary test directory."""
        self._tmp.cleanup()

    def _seed_three_clean_images(self) -> list[tuple[Path, str]]:
        """Write and ingest two JPEGs and one PNG into the workspace."""
        specs = [
            (
                "a.jpg",
                make_jpeg(64, 48, orientation=1, payload=b"aaa"),
                [1.0, 0.0, 0.0, 0.0],
                "dog",
            ),
            (
                "b.jpg",
                make_jpeg(64, 48, orientation=1, payload=b"bbb"),
                [0.85, 0.52678, 0.0, 0.0],
                "dog",
            ),
            (
                "c.png",
                make_png(32, 24, bit_depth=8, color_type=2, payload=b"ccc"),
                [0.0, 0.0, 1.0, 0.0],
                "car",
            ),
        ]
        out: list[tuple[Path, str]] = []
        for name, data, vec, label in specs:
            p = self.assets / name
            p.write_bytes(data)
            r = self.ledger.ingest(
                blob_path=p,
                modality="image",
                metadata={"label": label, "split": "val"},
                embedder_fingerprint_id=self.fp_id,
                vector=unit_vec(vec),
                source_path=name,
            )
            out.append((p, r.blob_sha256))
        return out

    def test_clean_ledger_and_workspace_pass_fast(self) -> None:
        """Verify clean ledger and workspace pass rapidly."""
        self._seed_three_clean_images()
        rep = verify_ledger(self.ledger.path)
        self.assertEqual(rep.status, STATUS_PASS)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.receipt_count, 3)
        self.assertLess(rep.elapsed_ms, 500.0)

        wrep = audit_workspace(self.ledger.path, self.assets)
        self.assertEqual(wrep.status, STATUS_PASS)
        self.assertTrue(wrep.passed)

    def test_detects_trigger_missing(self) -> None:
        """Verify dropping an immutability trigger reports TRIGGER_MISSING."""
        self._seed_three_clean_images()
        conn = sqlite3.connect(str(self.ledger.path))
        try:
            conn.execute("DROP TRIGGER trg_receipts_no_delete;")
            conn.commit()
        finally:
            conn.close()
        rep = verify_ledger(self.ledger.path)
        self.assertEqual(rep.status, STATUS_FAIL)
        self.assertIn("TRIGGER_MISSING", rep.codes)

    def test_detects_chain_tamper_on_vector_and_metadata(self) -> None:
        """Verify mutating stored vectors or metadata triggers CHAIN_TAMPER."""
        self._seed_three_clean_images()
        _drop_all_triggers(self.ledger.path)
        conn = sqlite3.connect(str(self.ledger.path))
        try:
            conn.execute(
                "UPDATE receipts SET vector_blob = ? WHERE seq = 2;",
                (sqlite3.Binary(struct.pack("<4f", 0.0, 0.0, 0.0, 1.0)),),
            )
            conn.execute(
                "UPDATE metadata_records "
                'SET canonical_json = \'{"label":"hacked","split":"val"}\';'
            )
            conn.commit()
        finally:
            conn.close()
        rep = verify_ledger(self.ledger.path)
        self.assertEqual(rep.status, STATUS_FAIL)
        self.assertIn("CHAIN_TAMPER", rep.codes)
        self.assertIn("TRIGGER_MISSING", rep.codes)

    def test_detects_orphan_vector_and_orphan_metadata(self) -> None:
        """Verify missing parent blob and unreferenced metadata are caught."""
        self._seed_three_clean_images()
        _drop_all_triggers(self.ledger.path)
        conn = sqlite3.connect(str(self.ledger.path))
        try:
            conn.execute("PRAGMA foreign_keys=OFF;")
            conn.execute(
                "DELETE FROM blobs WHERE blob_sha256 = "
                "(SELECT blob_sha256 FROM receipts WHERE seq = 1);"
            )
            conn.execute(
                """
                INSERT INTO metadata_records(
                    metadata_sha256,
                    canonical_json,
                    schema_json,
                    schema_fingerprint,
                    created_at_utc
                )
                VALUES (
                    ?,
                    '{"label":"ghost","split":"val"}',
                    '{"label":"str","split":"str"}',
                    ?,
                    '2026-01-01T00:00:00Z'
                );
                """,
                (
                    sha256_bytes(b'{"label":"ghost","split":"val"}'),
                    sha256_bytes(b'{"label":"str","split":"str"}'),
                ),
            )
            conn.commit()
        finally:
            conn.close()
        rep = verify_ledger(self.ledger.path)
        self.assertEqual(rep.status, STATUS_FAIL)
        self.assertIn("ORPHAN_VECTOR", rep.codes)
        self.assertIn("ORPHAN_METADATA", rep.codes)

    def test_detects_tampered_vector_invariants_even_after_rechain(
        self,
    ) -> None:
        """Verify vector invariant violations are caught even after rechain."""
        self._seed_three_clean_images()
        _drop_all_triggers(self.ledger.path)

        nan = float("nan")
        cases = (
            (struct.pack("<4f", nan, 0.0, 0.0, 0.0), "VECTOR_NAN_INF"),
            (struct.pack("<4f", 0.0, 0.0, 0.0, 0.0), "VECTOR_ZERO_NORM"),
            (struct.pack("<4f", 2.0, 0.0, 0.0, 0.0), "VECTOR_NORM_DRIFT"),
            (struct.pack("<3f", 1.0, 0.0, 0.0), "VECTOR_DIM_MISMATCH"),
        )
        for packed, expected_code in cases:
            conn = sqlite3.connect(str(self.ledger.path))
            try:
                conn.execute(
                    "UPDATE receipts SET vector_blob=? WHERE seq=1;",
                    (sqlite3.Binary(packed),),
                )
                conn.commit()
            finally:
                conn.close()
            _rechain_all_receipts(self.ledger.path)
            self.assertIn(expected_code, verify_ledger(self.ledger.path).codes)

    def test_detects_metadata_schema_drift(self) -> None:
        """Verify metadata value type drift reports METADATA_SCHEMA_DRIFT."""
        self._seed_three_clean_images()
        p4 = self.assets / "d.jpg"
        p4.write_bytes(make_jpeg(64, 48, orientation=1, payload=b"ddd"))
        self.ledger.ingest(
            blob_path=p4,
            modality="image",
            metadata={"label": 42, "split": "val"},
            embedder_fingerprint_id=self.fp_id,
            vector=unit_vec([0.0, 0.0, 0.0, 1.0]),
            source_path="d.jpg",
        )
        rep = verify_ledger(self.ledger.path)
        self.assertEqual(rep.status, STATUS_FAIL)
        self.assertIn("METADATA_SCHEMA_DRIFT", rep.codes)
        schema_findings = [
            f for f in rep.findings if f.code == "METADATA_SCHEMA_DRIFT"
        ]
        self.assertEqual(schema_findings[0].seq, 4)

    def test_detects_mixed_embedder_fingerprints_as_unaligned(self) -> None:
        """Verify mixed embedder spaces fail UNALIGNED unless allowed."""
        self._seed_three_clean_images()
        fp2_id = self.ledger.register_embedder(_fp("rev-2"))
        p4 = self.assets / "d.jpg"
        p4.write_bytes(make_jpeg(64, 48, orientation=1, payload=b"ddd"))
        self.ledger.ingest(
            blob_path=p4,
            modality="image",
            metadata={"label": "bus", "split": "val"},
            embedder_fingerprint_id=fp2_id,
            vector=unit_vec([0.0, 0.0, 0.0, 1.0]),
            source_path="d.jpg",
        )
        rep = verify_ledger(self.ledger.path)
        self.assertEqual(rep.status, STATUS_UNALIGNED)
        self.assertIn("EMBEDDER_FINGERPRINT_MISMATCH", rep.codes)

        rep_allowed = verify_ledger(
            self.ledger.path, allow_mixed_fingerprints=True
        )
        self.assertEqual(rep_allowed.status, STATUS_PASS)

    def test_detects_vector_collapse(self) -> None:
        """Verify near-identical vectors across blobs flag VECTOR_COLLAPSE."""
        for i, eps in enumerate((0.0, 0.0005, -0.0005, 0.0002)):
            self.ledger.ingest(
                blob_bytes=make_jpeg(
                    32, 32, orientation=1, payload=f"p{i}".encode()
                ),
                modality="image",
                metadata={"label": f"cls-{i}", "split": "val"},
                embedder_fingerprint_id=self.fp_id,
                vector=unit_vec([1.0, eps, 0.0, 0.0]),
                source_path=f"p{i}.jpg",
            )
        rep = verify_ledger(self.ledger.path)
        self.assertEqual(rep.status, STATUS_UNALIGNED)
        self.assertIn("VECTOR_COLLAPSE", rep.codes)

    def test_anchor_alignment_pass_and_collapse(self) -> None:
        """Verify anchor triplets pass above margin and fail below margin."""
        seeded = self._seed_three_clean_images()
        sha_a, sha_b, sha_c = seeded[0][1], seeded[1][1], seeded[2][1]
        # cos(a, b) ~= 0.85, cos(a, c) == 0.0 -> margin ~= 0.85
        self.ledger.add_anchor_pair(
            sha_a, sha_b, sha_c, min_margin=0.5, label="dogs-vs-car"
        )
        self.assertEqual(verify_ledger(self.ledger.path).status, STATUS_PASS)

        # Register an unreachable margin to trigger ANCHOR_ALIGNMENT_COLLAPSE
        self.ledger.add_anchor_pair(
            sha_a, sha_b, sha_c, min_margin=0.95, label="strict-margin"
        )
        rep = verify_ledger(self.ledger.path)
        self.assertEqual(rep.status, STATUS_UNALIGNED)
        self.assertIn("ANCHOR_ALIGNMENT_COLLAPSE", rep.codes)

    def test_anchor_tamper_detected_as_chain_tamper(self) -> None:
        """Verify mutating an anchor record reports CHAIN_TAMPER."""
        seeded = self._seed_three_clean_images()
        sha_a, sha_b, sha_c = seeded[0][1], seeded[1][1], seeded[2][1]
        self.ledger.add_anchor_pair(
            sha_a, sha_b, sha_c, min_margin=0.5, label="ok"
        )
        _drop_all_triggers(self.ledger.path)
        conn = sqlite3.connect(str(self.ledger.path))
        try:
            conn.execute("UPDATE anchor_pairs SET min_margin = -1.0;")
            conn.commit()
        finally:
            conn.close()
        rep = verify_ledger(self.ledger.path)
        self.assertIn("CHAIN_TAMPER", rep.codes)

    def test_workspace_exif_orientation_flip_1_to_6(self) -> None:
        """Verify on-disk EXIF flip 1->6 reports EXIF_ORIENTATION_DRIFT."""
        seeded = self._seed_three_clean_images()
        # Silently flip EXIF orientation from 1 -> 6 on a.jpg
        seeded[0][0].write_bytes(
            make_jpeg(64, 48, orientation=6, payload=b"aaa")
        )
        rep = audit_workspace(self.ledger.path, self.assets)
        self.assertEqual(rep.status, STATUS_FAIL)
        self.assertIn("EXIF_ORIENTATION_DRIFT", rep.codes)
        self.assertIn("BLOB_BYTES_DRIFT", rep.codes)
        exif_f = [
            f for f in rep.findings if f.code == "EXIF_ORIENTATION_DRIFT"
        ][0]
        self.assertEqual(exif_f.source_path, "a.jpg")
        assert exif_f.details is not None
        self.assertEqual(exif_f.details["expected_orientation"], 1)
        self.assertEqual(exif_f.details["actual_orientation"], 6)

    def test_workspace_png_header_drift(self) -> None:
        """Verify on-disk PNG header change reports IMAGE_HEADER_DRIFT."""
        seeded = self._seed_three_clean_images()
        # Change PNG dimensions and color_type on c.png
        seeded[2][0].write_bytes(
            make_png(64, 48, bit_depth=8, color_type=6, payload=b"ccc")
        )
        rep = audit_workspace(self.ledger.path, self.assets)
        self.assertEqual(rep.status, STATUS_FAIL)
        self.assertIn("IMAGE_HEADER_DRIFT", rep.codes)
        self.assertIn("BLOB_BYTES_DRIFT", rep.codes)

    def test_workspace_pixel_bytes_drift_without_header_change(self) -> None:
        """Verify scan byte overwrite with same header flags byte drift."""
        seeded = self._seed_three_clean_images()
        # Overwrite scan bytes with exact same JPEG header and EXIF orientation
        seeded[0][0].write_bytes(
            make_jpeg(64, 48, orientation=1, payload=b"ZZZ")
        )
        rep = audit_workspace(self.ledger.path, self.assets)
        self.assertEqual(rep.status, STATUS_FAIL)
        self.assertEqual(rep.codes, ("BLOB_BYTES_DRIFT",))

    def test_workspace_missing_blob_on_disk(self) -> None:
        """Verify deleted asset on disk flags MISSING_BLOB_ON_DISK."""
        seeded = self._seed_three_clean_images()
        seeded[1][0].unlink()
        rep = audit_workspace(self.ledger.path, self.assets)
        self.assertEqual(rep.status, STATUS_FAIL)
        self.assertEqual(rep.codes, ("MISSING_BLOB_ON_DISK",))

    def test_diff_snapshots_same_and_different_embedders(self) -> None:
        """Verify snapshot diff tracks additions and embedder mismatches."""
        self._seed_three_clean_images()
        out_dir = self.root / "exports"
        snap1 = export_snapshot(self.ledger.path, out_dir, snapshot_name="s1")

        # Identical diff
        same = diff_snapshots(snap1.snapshot_dir, snap1.snapshot_dir)
        self.assertTrue(same["passed"])
        self.assertTrue(same["identical_snapshots"])

        # Add one more image and export s2
        p4 = self.assets / "d.jpg"
        p4.write_bytes(make_jpeg(64, 48, orientation=1, payload=b"ddd"))
        self.ledger.ingest(
            blob_path=p4,
            modality="image",
            metadata={"label": "bike", "split": "val"},
            embedder_fingerprint_id=self.fp_id,
            vector=unit_vec([0.0, 0.0, 0.0, 1.0]),
            source_path="d.jpg",
        )
        snap2 = export_snapshot(self.ledger.path, out_dir, snapshot_name="s2")
        d12 = diff_snapshots(snap1.snapshot_dir, snap2.snapshot_dir)
        self.assertTrue(d12["passed"])
        self.assertEqual(d12["added_keys"], ["d.jpg"])
        self.assertEqual(d12["removed_keys"], [])

        # Different embedder snapshot
        fp2_id = self.ledger.register_embedder(_fp("rev-2"))
        self.ledger.ingest(
            blob_path=p4,
            modality="image",
            metadata={"label": "bike", "split": "val"},
            embedder_fingerprint_id=fp2_id,
            vector=unit_vec([0.5, 0.5, 0.5, 0.5]),
            source_path="d.jpg",
        )
        snap3 = export_snapshot(
            self.ledger.path, out_dir, fingerprint=fp2_id, snapshot_name="s3"
        )
        d23 = diff_snapshots(snap2.snapshot_dir, snap3.snapshot_dir)
        self.assertFalse(d23["passed"])
        self.assertEqual(d23["status"], STATUS_UNALIGNED)
        self.assertIn("EMBEDDER_FINGERPRINT_MISMATCH", d23["codes"])

    def test_detects_sequence_gap_tamper(self) -> None:
        """Verify deleting a middle receipt flags CHAIN_TAMPER."""
        self._seed_three_clean_images()
        _drop_all_triggers(self.ledger.path)
        conn = sqlite3.connect(str(self.ledger.path))
        try:
            conn.execute("DELETE FROM receipts WHERE seq = 2;")
            conn.commit()
        finally:
            conn.close()
        rep = verify_ledger(self.ledger.path)
        self.assertEqual(rep.status, STATUS_FAIL)
        self.assertIn("CHAIN_TAMPER", rep.codes)

    def test_reingest_updated_file_same_source_path_audits_against_latest(
        self,
    ) -> None:
        """Verify workspace audit checks against the latest sealed receipt."""
        seeded = self._seed_three_clean_images()
        # Update a.jpg on disk and seal a new append-only receipt for a.jpg
        seeded[0][0].write_bytes(
            make_jpeg(64, 48, orientation=1, payload=b"aaa-v2")
        )
        self.ledger.ingest(
            blob_path=seeded[0][0],
            modality="image",
            metadata={"label": "dog", "split": "val"},
            embedder_fingerprint_id=self.fp_id,
            vector=unit_vec([0.95, 0.31225, 0.0, 0.0]),
            source_path="a.jpg",
        )
        self.assertEqual(
            audit_workspace(self.ledger.path, self.assets).status, STATUS_PASS
        )

        # Mutate a.jpg again without ingesting -> caught immediately
        seeded[0][0].write_bytes(
            make_jpeg(64, 48, orientation=1, payload=b"aaa-unsealed")
        )
        self.assertEqual(
            audit_workspace(self.ledger.path, self.assets).codes,
            ("BLOB_BYTES_DRIFT",),
        )

    def test_verify_ledger_sampled_collapse_and_sub_100ms_speed(self) -> None:
        """Verify 150-row sampled collapse check finishes under 100ms."""
        ledger_fast = EmbedLedger(self.root / "fast.sqlite")
        ledger_fast.init()
        fp64 = ledger_fast.register_embedder(_fp("rev-64", dim=16))

        for i in range(150):
            angle = (i * 0.73) % (2.0 * math.pi)
            vec = [0.0] * 16
            vec[i % 16] = math.cos(angle)
            vec[(i + 1) % 16] = math.sin(angle)
            ledger_fast.ingest(
                blob_bytes=f"blob-{i}".encode("ascii"),
                modality="text",
                metadata={"idx": i},
                embedder_fingerprint_id=fp64,
                vector=unit_vec(vec),
                source_path=f"t{i}.txt",
            )
        rep = verify_ledger(ledger_fast.path)
        self.assertEqual(rep.status, STATUS_PASS)
        self.assertEqual(rep.receipt_count, 150)
        self.assertLess(rep.elapsed_ms, 100.0)


if __name__ == "__main__":
    unittest.main()
