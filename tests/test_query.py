"""Adversarial tests for metadata prefiltering and single-space search."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from _fixtures import unit_vec
from vl_embed_lock.ledger import EmbedderFingerprint, EmbedLedger
from vl_embed_lock.query import QueryAlignmentError, query_ledger


def _fp(rev: str = "rev-1") -> EmbedderFingerprint:
    """Return a standard 4D L2 embedder fingerprint for query tests."""
    return EmbedderFingerprint(
        model_id="q-enc",
        model_revision=rev,
        preprocess_sha256="3" * 64,
        dtype="float32",
        dim=4,
        norm_mode="l2",
        device_arch="cpu",
    )


class TestQuery(unittest.TestCase):
    """Test exact structured metadata prefiltering and space isolation."""

    def setUp(self) -> None:
        """Create a temporary initialized ledger seeded with four blobs."""
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ledger = EmbedLedger(self.root / "embed.sqlite")
        self.ledger.init()
        self.fp1 = self.ledger.register_embedder(_fp("rev-1"))
        self._seed()

    def tearDown(self) -> None:
        """Remove temporary test directory."""
        self._tmp.cleanup()

    def _seed(self) -> None:
        """Ingest four binary blobs with varied typed metadata fields."""
        items = [
            (
                b"b1",
                {"split": "train", "flag": True, "count": 1, "note": None},
                [1.0, 0.0, 0.0, 0.0],
                "b1.bin",
            ),
            (
                b"b2",
                {"split": "val", "flag": False, "count": 1, "note": "ok"},
                [0.9, 0.43589, 0.0, 0.0],
                "b2.bin",
            ),
            (
                b"b3",
                {"split": "val", "flag": True, "count": 2, "note": None},
                [0.0, 1.0, 0.0, 0.0],
                "b3.bin",
            ),
            (
                b"b4",
                {"split": "val", "flag": False, "count": "1", "note": "str"},
                [0.0, 0.0, 1.0, 0.0],
                "b4.bin",
            ),
        ]
        for data, meta, vec, path in items:
            self.ledger.ingest(
                blob_bytes=data,
                modality="binary",
                metadata=meta,
                embedder_fingerprint_id=self.fp1,
                vector=unit_vec(vec),
                source_path=path,
            )

    def test_exact_prefilter_excludes_closer_unmatched_rows(self) -> None:
        """Verify metadata prefilter excludes closer unmatched vectors."""
        # Query [1, 0, 0, 0] matches b1 with cosine 1.0, but split="val"
        # must exclude b1 before scoring.
        res = query_ledger(
            self.ledger.path,
            [1.0, 0.0, 0.0, 0.0],
            filters={"split": "val"},
            top_k=5,
        )
        self.assertEqual(res.total_space_rows, 4)
        self.assertEqual(res.prefilter_matched_rows, 3)
        self.assertEqual(
            [h.source_path for h in res.hits], ["b2.bin", "b3.bin", "b4.bin"]
        )
        self.assertAlmostEqual(res.hits[0].score, 0.9, places=4)

    def test_type_strict_metadata_filters(self) -> None:
        """Verify bool, int, str, and null filters do not cross-match."""
        qvec = [1.0, 0.0, 0.0, 0.0]
        res_bool = query_ledger(
            self.ledger.path, qvec, filters={"flag": True}
        )
        self.assertEqual(
            {h.source_path for h in res_bool.hits}, {"b1.bin", "b3.bin"}
        )

        res_int = query_ledger(self.ledger.path, qvec, filters={"count": 1})
        self.assertEqual(
            {h.source_path for h in res_int.hits}, {"b1.bin", "b2.bin"}
        )

        res_str = query_ledger(self.ledger.path, qvec, filters={"count": "1"})
        self.assertEqual({h.source_path for h in res_str.hits}, {"b4.bin"})

        res_null = query_ledger(
            self.ledger.path, qvec, filters={"note": None}
        )
        self.assertEqual(
            {h.source_path for h in res_null.hits}, {"b1.bin", "b3.bin"}
        )

    def test_refuses_mixed_fingerprints_with_unaligned_error(self) -> None:
        """Verify mixed embedder spaces fail closed unless isolated."""
        fp2 = self.ledger.register_embedder(_fp("rev-2"))
        self.ledger.ingest(
            blob_bytes=b"b5",
            modality="binary",
            metadata={"split": "val", "flag": True, "count": 5, "note": None},
            embedder_fingerprint_id=fp2,
            vector=unit_vec([0.0, 0.0, 0.0, 1.0]),
            source_path="b5.bin",
        )
        with self.assertRaises(QueryAlignmentError) as ctx:
            query_ledger(self.ledger.path, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(ctx.exception.code, "UNALIGNED_MIXED_FINGERPRINTS")

        # Selecting explicit fingerprint isolates cleanly
        res2 = query_ledger(
            self.ledger.path, [0.0, 0.0, 0.0, 1.0], fingerprint=fp2
        )
        self.assertEqual([h.source_path for h in res2.hits], ["b5.bin"])

    def test_refuses_invalid_query_vectors_and_tampered_ledger(self) -> None:
        """Verify invalid query vectors and dropped triggers fail closed."""
        with self.assertRaises(QueryAlignmentError) as ctx:
            query_ledger(self.ledger.path, [1.0, 0.0])
        self.assertEqual(ctx.exception.code, "VECTOR_DIM_MISMATCH")

        with self.assertRaises(QueryAlignmentError) as ctx:
            query_ledger(self.ledger.path, [float("nan"), 0.0, 0.0, 0.0])
        self.assertEqual(ctx.exception.code, "VECTOR_NAN_INF")

        with self.assertRaises(QueryAlignmentError) as ctx:
            query_ledger(self.ledger.path, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(ctx.exception.code, "VECTOR_ZERO_NORM")

        # Drop trigger -> query fails closed
        conn = sqlite3.connect(str(self.ledger.path))
        try:
            conn.execute("DROP TRIGGER trg_receipts_no_update;")
            conn.commit()
        finally:
            conn.close()
        with self.assertRaises(QueryAlignmentError) as ctx:
            query_ledger(self.ledger.path, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(ctx.exception.code, "TRIGGER_MISSING")

    def test_pure_stdlib_and_numpy_paths_match(self) -> None:
        """Verify pure-stdlib and optional NumPy search rankings match."""
        q = [0.6, 0.8, 0.0, 0.0]
        r_py = query_ledger(self.ledger.path, q, use_numpy=False)
        r_np = query_ledger(self.ledger.path, q, use_numpy=True)
        self.assertEqual(
            [h.seq for h in r_py.hits], [h.seq for h in r_np.hits]
        )
        for hp, hn in zip(r_py.hits, r_np.hits):
            self.assertAlmostEqual(hp.score, hn.score, places=5)

    def test_empty_ledger_query_returns_empty_result(self) -> None:
        """Verify querying an initialized empty ledger returns zero hits."""
        empty = EmbedLedger(self.root / "empty.sqlite")
        empty.init()
        res = query_ledger(empty.path, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(res.total_space_rows, 0)
        self.assertEqual(res.hits, ())


if __name__ == "__main__":
    unittest.main()
