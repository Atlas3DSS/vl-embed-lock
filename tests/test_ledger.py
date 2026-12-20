"""Adversarial tests for the atomic SQLite WAL append-only ledger."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from _fixtures import make_jpeg, unit_vec
from vl_embed_lock.canonical import CanonicalJSONError, sha256_bytes
from vl_embed_lock.ledger import (
    REQUIRED_TRIGGERS,
    BlobConflictError,
    CASConflictError,
    EmbedderFingerprint,
    EmbedderNotFoundError,
    EmbedLedger,
    VectorValidationError,
    open_connection,
)
from vl_embed_lock.npy_io import pack_f32_vector


def _default_embedder(
    dim: int = 4,
    norm_mode: str = "l2",
    revision: str = "rev-1",
) -> EmbedderFingerprint:
    """Return a default embedder fingerprint for ledger unit tests."""
    return EmbedderFingerprint(
        model_id="test-vision-enc",
        model_revision=revision,
        preprocess_sha256="a" * 64,
        dtype="float32",
        dim=dim,
        norm_mode=norm_mode,
        device_arch="cpu",
    )


class TestEmbedLedger(unittest.TestCase):
    """Test ledger initialization, triggers, CAS, and vector validation."""

    def setUp(self) -> None:
        """Create a fresh initialized ledger with one registered embedder."""
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ledger = EmbedLedger(self.root / "embed.sqlite")
        self.ledger.init()
        self.fp = _default_embedder()
        self.fp_id = self.ledger.register_embedder(self.fp)

    def tearDown(self) -> None:
        """Remove temporary test directory."""
        self._tmp.cleanup()

    def test_init_wal_mode_and_immutability_triggers(self) -> None:
        """Verify WAL journal mode and all 12 immutability triggers exist."""
        with open_connection(self.ledger.path, readonly=True) as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")
            trgs = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger';"
                ).fetchall()
            }
            for req in REQUIRED_TRIGGERS:
                self.assertIn(req, trgs)

    def test_triggers_block_update_and_delete_on_all_tables(self) -> None:
        """Verify UPDATE and DELETE abort on all six ledger tables."""
        img = make_jpeg(32, 32, orientation=1)
        r = self.ledger.ingest(
            blob_bytes=img,
            modality="image",
            metadata={"label": "cat"},
            embedder_fingerprint_id=self.fp_id,
            vector=unit_vec([1.0, 0.0, 0.0, 0.0]),
            source_path="cat.jpg",
        )
        self.ledger.add_anchor_pair(
            r.blob_sha256, r.blob_sha256, r.blob_sha256, min_margin=0.0
        )
        statements = (
            "UPDATE receipts SET source_path = 'hacked.jpg' WHERE seq = 1;",
            "DELETE FROM receipts WHERE seq = 1;",
            "UPDATE blobs SET modality = 'binary';",
            "DELETE FROM blobs;",
            "UPDATE metadata_records SET canonical_json = '{}';",
            "DELETE FROM metadata_records;",
            "UPDATE embedders SET dtype = 'float16';",
            "DELETE FROM embedders;",
            "UPDATE anchor_pairs SET min_margin = -1.0;",
            "DELETE FROM anchor_pairs;",
            "UPDATE ledger_meta SET value = '99' "
            "WHERE key = 'schema_version';",
            "DELETE FROM ledger_meta;",
        )
        with open_connection(self.ledger.path, readonly=False) as conn:
            for sql in statements:
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(sql)

    def test_embedder_fingerprint_idempotency_and_sensitivity(self) -> None:
        """Verify fingerprint ID is idempotent and sensitive to every field."""
        fp_id_again = self.ledger.register_embedder(self.fp)
        self.assertEqual(fp_id_again, self.fp_id)
        variants = (
            EmbedderFingerprint(
                "other-model", "rev-1", "a" * 64, "float32", 4, "l2", "cpu"
            ),
            EmbedderFingerprint(
                "test-vision-enc", "rev-2", "a" * 64, "float32", 4, "l2", "cpu"
            ),
            EmbedderFingerprint(
                "test-vision-enc", "rev-1", "b" * 64, "float32", 4, "l2", "cpu"
            ),
            EmbedderFingerprint(
                "test-vision-enc", "rev-1", "a" * 64, "float16", 4, "l2", "cpu"
            ),
            EmbedderFingerprint(
                "test-vision-enc", "rev-1", "a" * 64, "float32", 8, "l2", "cpu"
            ),
            EmbedderFingerprint(
                "test-vision-enc",
                "rev-1",
                "a" * 64,
                "float32",
                4,
                "raw",
                "cpu",
            ),
            EmbedderFingerprint(
                "test-vision-enc",
                "rev-1",
                "a" * 64,
                "float32",
                4,
                "l2",
                "cuda-sm89",
            ),
        )
        for changed in variants:
            self.assertNotEqual(changed.fingerprint_id, self.fp_id)

    def test_atomic_ingest_and_hash_chain(self) -> None:
        """Verify sequential ingestion links prev_hash and advances tip."""
        r1 = self.ledger.ingest(
            blob_bytes=make_jpeg(32, 32, orientation=1, payload=b"1"),
            modality="image",
            metadata={"id": 1},
            embedder_fingerprint_id=self.fp_id,
            vector=unit_vec([1.0, 0.0, 0.0, 0.0]),
            source_path="1.jpg",
            expected_seq=0,
        )
        r2 = self.ledger.ingest(
            blob_bytes=make_jpeg(32, 32, orientation=1, payload=b"2"),
            modality="image",
            metadata={"id": 2},
            embedder_fingerprint_id=self.fp_id,
            vector=unit_vec([0.0, 1.0, 0.0, 0.0]),
            source_path="2.jpg",
            expected_seq=1,
        )
        self.assertEqual(r1.seq, 1)
        self.assertEqual(r1.prev_hash, "0" * 64)
        self.assertEqual(r2.seq, 2)
        self.assertEqual(r2.prev_hash, r1.entry_hash)
        self.assertEqual(self.ledger.tip(), (2, r2.entry_hash))

    def test_cas_conflict_aborts_atomically(self) -> None:
        """Verify stale expected_seq raises CAS_CONFLICT without writing."""
        self.ledger.ingest(
            blob_bytes=b"abc",
            modality="binary",
            metadata={"k": "v"},
            embedder_fingerprint_id=self.fp_id,
            vector=unit_vec([1.0, 0.0, 0.0, 0.0]),
            source_path="a.bin",
            expected_seq=0,
        )
        with self.assertRaises(CASConflictError) as ctx:
            self.ledger.ingest(
                blob_bytes=b"def",
                modality="binary",
                metadata={"k": "v2"},
                embedder_fingerprint_id=self.fp_id,
                vector=unit_vec([0.0, 1.0, 0.0, 0.0]),
                source_path="b.bin",
                expected_seq=0,
            )
        self.assertEqual(ctx.exception.code, "CAS_CONFLICT")
        self.assertEqual(self.ledger.tip()[0], 1)

    def test_rejects_dim_mismatch(self) -> None:
        """Verify wrong vector length raises VECTOR_DIM_MISMATCH."""
        with self.assertRaises(VectorValidationError) as ctx:
            self.ledger.ingest(
                blob_bytes=b"x",
                modality="binary",
                metadata={"k": 1},
                embedder_fingerprint_id=self.fp_id,
                vector=[1.0, 0.0, 0.0],
            )
        self.assertEqual(ctx.exception.code, "VECTOR_DIM_MISMATCH")

    def test_rejects_nan_inf_and_f32_overflow(self) -> None:
        """Verify NaN, Inf, float32 overflow, and bool fail VECTOR_NAN_INF."""
        for bad_vec in (
            [float("nan"), 0.0, 0.0, 1.0],
            [float("inf"), 0.0, 0.0, 0.0],
            [float("-inf"), 0.0, 0.0, 0.0],
            [1e300, 0.0, 0.0, 0.0],
            [True, 0.0, 0.0, 0.0],
        ):
            with self.assertRaises(VectorValidationError) as ctx:
                self.ledger.ingest(
                    blob_bytes=b"x",
                    modality="binary",
                    metadata={"k": 1},
                    embedder_fingerprint_id=self.fp_id,
                    vector=bad_vec,
                )
            self.assertEqual(ctx.exception.code, "VECTOR_NAN_INF")

    def test_rejects_zero_norm_vector(self) -> None:
        """Verify zero and sub-epsilon norm vectors fail VECTOR_ZERO_NORM."""
        for bad_vec in ([0.0, 0.0, 0.0, 0.0], [1e-16, 0.0, 0.0, 0.0]):
            with self.assertRaises(VectorValidationError) as ctx:
                self.ledger.ingest(
                    blob_bytes=b"x",
                    modality="binary",
                    metadata={"k": 1},
                    embedder_fingerprint_id=self.fp_id,
                    vector=bad_vec,
                )
            self.assertEqual(ctx.exception.code, "VECTOR_ZERO_NORM")

    def test_rejects_unit_norm_drift_in_l2_mode_allows_raw_mode(self) -> None:
        """Verify non-unit vectors fail in l2 mode and pass in raw mode."""
        with self.assertRaises(VectorValidationError) as ctx:
            self.ledger.ingest(
                blob_bytes=b"x",
                modality="binary",
                metadata={"k": 1},
                embedder_fingerprint_id=self.fp_id,
                vector=[2.0, 0.0, 0.0, 0.0],
            )
        self.assertEqual(ctx.exception.code, "VECTOR_NORM_DRIFT")

        raw_fp = _default_embedder(norm_mode="raw")
        raw_id = self.ledger.register_embedder(raw_fp)
        r = self.ledger.ingest(
            blob_bytes=b"x",
            modality="binary",
            metadata={"k": 1},
            embedder_fingerprint_id=raw_id,
            vector=[2.0, 0.0, 0.0, 0.0],
        )
        self.assertAlmostEqual(r.vector_l2_norm, 2.0, places=5)

    def test_expected_vector_sha256_and_strict_metadata_json(self) -> None:
        """Verify expected vector SHA check and strict JSON parsing."""
        vec = unit_vec([0.6, 0.8, 0.0, 0.0])
        blob_bytes, _ = pack_f32_vector(vec)
        good_sha = sha256_bytes(blob_bytes)
        with self.assertRaises(VectorValidationError) as ctx:
            self.ledger.ingest(
                blob_bytes=b"ok",
                modality="binary",
                metadata={"k": 1},
                embedder_fingerprint_id=self.fp_id,
                vector=vec,
                expected_vector_sha256="f" * 64,
            )
        self.assertEqual(ctx.exception.code, "VECTOR_HASH_MISMATCH")

        with self.assertRaises(CanonicalJSONError):
            self.ledger.ingest(
                blob_bytes=b"ok",
                modality="binary",
                metadata='{"k": 1, "k": 2}',
                embedder_fingerprint_id=self.fp_id,
                vector=vec,
            )

        r = self.ledger.ingest(
            blob_bytes=b"ok",
            modality="binary",
            metadata='{"k": 1}',
            embedder_fingerprint_id=self.fp_id,
            vector=vec,
            expected_vector_sha256=good_sha,
        )
        self.assertEqual(r.vector_sha256, good_sha)

    def test_unregistered_embedder_and_blob_modality_conflict(self) -> None:
        """Verify unknown embedders and conflicting blob modalities fail."""
        with self.assertRaises(EmbedderNotFoundError):
            self.ledger.ingest(
                blob_bytes=b"hello",
                modality="text",
                metadata={"k": 1},
                embedder_fingerprint_id="0" * 64,
                vector=unit_vec([1.0, 0.0, 0.0, 0.0]),
            )
        self.ledger.ingest(
            blob_bytes=b"hello",
            modality="text",
            metadata={"k": 1},
            embedder_fingerprint_id=self.fp_id,
            vector=unit_vec([1.0, 0.0, 0.0, 0.0]),
        )
        with self.assertRaises(BlobConflictError):
            self.ledger.ingest(
                blob_bytes=b"hello",
                modality="binary",
                metadata={"k": 2},
                embedder_fingerprint_id=self.fp_id,
                vector=unit_vec([0.0, 1.0, 0.0, 0.0]),
            )

    def test_optional_numpy_array_vector_ingest(self) -> None:
        """Verify 1D float32 NumPy arrays ingest cleanly when installed."""
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            self.skipTest("numpy not installed")
        arr = np.asarray([0.0, 0.6, 0.8, 0.0], dtype=np.float32)
        r = self.ledger.ingest(
            blob_bytes=b"np-blob",
            modality="binary",
            metadata={"src": "numpy"},
            embedder_fingerprint_id=self.fp_id,
            vector=arr,
        )
        self.assertAlmostEqual(r.vector_l2_norm, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
