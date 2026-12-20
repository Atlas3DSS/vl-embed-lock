"""Exact structured metadata prefiltering and single-space cosine search."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit import verify_ledger
from .canonical import (
    CanonicalJSONError,
    canonical_json_dumps,
    strict_json_loads,
)
from .ledger import DEFAULT_NORM_EPS, LedgerError, open_connection
from .npy_io import (
    cosine_similarity,
    l2_norm,
    pack_f32_vector,
    unpack_f32_vector,
)


class QueryAlignmentError(LedgerError):
    """Raised when querying across mixed or unverified embedder spaces."""


@dataclass(frozen=True)
class QueryHit:
    """Single ranked cosine similarity match returned by ``query_ledger``.

    Attributes:
        rank: 1-based rank position within the returned result list.
        score: Cosine similarity between query vector and row vector.
        seq: Monotonic ledger receipt sequence number.
        receipt_id: Immutable receipt hash identifier.
        blob_sha256: SHA-256 digest of the matched blob bytes.
        source_path: Logical relative source path recorded at ingestion.
        metadata: Decoded canonical metadata dictionary for the matched row.
    """

    rank: int
    score: float
    seq: int
    receipt_id: str
    blob_sha256: str
    source_path: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this hit to a JSON-ready dictionary.

        Returns:
            Dictionary representation with ``score`` rounded to 8 decimals.
        """
        return {
            "blob_sha256": self.blob_sha256,
            "metadata": self.metadata,
            "rank": self.rank,
            "receipt_id": self.receipt_id,
            "score": round(self.score, 8),
            "seq": self.seq,
            "source_path": self.source_path,
        }


@dataclass(frozen=True)
class QueryResult:
    """Structured result of an exact prefiltered single-space cosine query.

    Attributes:
        embedder_fingerprint_id: Active verified embedder space identifier.
        total_space_rows: Total receipt count inside the queried space.
        prefilter_matched_rows: Rows passing exact metadata filters before
            scoring.
        filters: Exact metadata filter mapping applied to the query.
        hits: Ordered tuple of top-k ``QueryHit`` results.
    """

    embedder_fingerprint_id: str
    total_space_rows: int
    prefilter_matched_rows: int
    filters: dict[str, Any]
    hits: tuple[QueryHit, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this query result to a JSON-ready dictionary.

        Returns:
            Dictionary containing space metadata, counts, filters, and hits.
        """
        return {
            "embedder_fingerprint_id": self.embedder_fingerprint_id,
            "filters": self.filters,
            "hit_count": len(self.hits),
            "hits": [h.to_dict() for h in self.hits],
            "prefilter_matched_rows": self.prefilter_matched_rows,
            "total_space_rows": self.total_space_rows,
        }


def _strict_equals(actual: Any, expected: Any) -> bool:
    """Compare two JSON values with strict Python type equality.

    Prevents ``bool`` ``True`` from matching ``int`` ``1`` or ``False`` from
    matching ``0``.

    Args:
        actual: Metadata value extracted from a ledger row.
        expected: Target filter value.

    Returns:
        ``True`` if both values share the same exact Python type and value.
    """
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            return False
        return all(_strict_equals(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list):
        if len(actual) != len(expected):
            return False
        return all(_strict_equals(a, b) for a, b in zip(actual, expected))
    return bool(actual == expected)


def _matches_exact_filters(
    metadata: dict[str, Any], filters: dict[str, Any]
) -> bool:
    """Check whether ``metadata`` matches every exact key/value in ``filters``.

    Args:
        metadata: Decoded row metadata dictionary.
        filters: Required top-level key/value pairs.

    Returns:
        ``True`` when all filter keys exist and strictly equal their values.
    """
    for key, expected_val in filters.items():
        if key not in metadata:
            return False
        if not _strict_equals(metadata[key], expected_val):
            return False
    return True


def _validate_query_vector(
    query_vector: Any, expected_dim: int
) -> tuple[float, ...]:
    """Validate and float32-normalize a query vector against embedder dim.

    Args:
        query_vector: 1D numeric sequence or optional ``numpy.ndarray``.
        expected_dim: Dimensionality declared by the active embedder space.

    Returns:
        Unpacked IEEE-754 float32 tuple for scoring.

    Raises:
        QueryAlignmentError: If dimension mismatches, values are non-finite or
            non-numeric, or the L2 norm is at or below ``DEFAULT_NORM_EPS``.
    """
    if hasattr(query_vector, "tolist") and not isinstance(
        query_vector, (list, tuple, bytes, bytearray)
    ):
        query_vector = query_vector.tolist()
    if isinstance(query_vector, (str, bytes, bytearray)) or not hasattr(
        query_vector, "__len__"
    ):
        raise QueryAlignmentError(
            "VECTOR_DIM_MISMATCH",
            "query_vector must be a 1D numeric sequence",
        )
    vals = list(query_vector)
    if len(vals) != expected_dim:
        raise QueryAlignmentError(
            "VECTOR_DIM_MISMATCH",
            f"query_vector dim {len(vals)} != embedder dim {expected_dim}",
        )
    for idx, v in enumerate(vals):
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(float(v))
        ):
            raise QueryAlignmentError(
                "VECTOR_NAN_INF",
                f"query_vector contains invalid element at index {idx}: {v!r}",
            )
    try:
        _blob, unpacked = pack_f32_vector(vals)
    except ValueError as exc:
        raise QueryAlignmentError("VECTOR_NAN_INF", str(exc)) from exc
    if l2_norm(unpacked) <= DEFAULT_NORM_EPS:
        raise QueryAlignmentError(
            "VECTOR_ZERO_NORM", "query_vector has zero L2 norm"
        )
    return unpacked


def _batch_cosine_scores(
    query: tuple[float, ...],
    candidate_blobs: list[bytes],
    *,
    use_numpy: bool = True,
) -> list[float]:
    """Compute cosine similarities between ``query`` and ``<f4`` row blobs.

    Uses optional ``numpy`` matrix multiplication when installed and enabled;
    falls back transparently to pure-stdlib ``cosine_similarity``.

    Args:
        query: Validated float32 query vector tuple.
        candidate_blobs: List of raw little-endian ``<f4`` vector byte rows.
        use_numpy: Whether to attempt optional NumPy acceleration.

    Returns:
        Cosine similarity scores aligned with ``candidate_blobs``.
    """
    if not candidate_blobs:
        return []
    if use_numpy:
        try:
            import numpy as np  # type: ignore[import-not-found]

            q = np.asarray(query, dtype=np.float32)
            q_norm = float(np.linalg.norm(q))
            mat = np.frombuffer(
                b"".join(candidate_blobs), dtype="<f4"
            ).reshape(len(candidate_blobs), len(query))
            norms = np.linalg.norm(mat, axis=1)
            dots = mat @ q
            return [
                float(d / (n * q_norm))
                for d, n in zip(dots.tolist(), norms.tolist())
            ]
        except ImportError:
            pass
    return [
        cosine_similarity(query, unpack_f32_vector(b)) for b in candidate_blobs
    ]


def query_ledger(
    ledger_path: str | Path,
    query_vector: Any,
    *,
    filters: dict[str, Any] | None = None,
    fingerprint: str | None = None,
    top_k: int = 10,
    verify_first: bool = True,
    use_numpy: bool = True,
) -> QueryResult:
    """Run exact metadata prefiltering followed by single-space cosine search.

    Fails closed with ``UNALIGNED_MIXED_FINGERPRINTS`` when multiple embedder
    spaces exist and no explicit ``fingerprint`` is selected.

    Args:
        ledger_path: Path to the SQLite embedding ledger.
        query_vector: 1D numeric sequence or optional ``numpy.ndarray``.
        filters: Optional exact top-level metadata key/value filter dict.
        fingerprint: Optional embedder fingerprint ID to isolate. Required when
            the ledger holds more than one embedder space.
        top_k: Maximum number of ranked hits to return. Must be positive.
        verify_first: If ``True``, run ``verify_ledger`` before querying.
        use_numpy: If ``True``, accelerate scoring with optional ``numpy``.

    Returns:
        ``QueryResult`` with deterministically ranked ``QueryHit`` entries.

    Raises:
        ValueError: If ``top_k <= 0``.
        CanonicalJSONError: If ``filters`` is not a strict canonical JSON dict.
        QueryAlignmentError: If ledger verification fails, spaces are mixed,
            ``fingerprint`` is unregistered, or ``query_vector`` is invalid.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    clean_filters: dict[str, Any] = {}
    if filters is not None:
        if not isinstance(filters, dict):
            raise CanonicalJSONError("filters must be a JSON object")
        # Validate filter keys/values under strict canonical JSON rules.
        canonical_json_dumps(filters)
        clean_filters = dict(filters)

    if verify_first:
        report = verify_ledger(
            ledger_path,
            expected_fingerprint=None,
            filter_fingerprint=fingerprint,
            allow_mixed_fingerprints=(fingerprint is not None),
            check_metadata_schema=False,
        )
        # Distinguish mixed-fingerprint error cleanly as
        # UNALIGNED_MIXED_FINGERPRINTS.
        if not report.passed:
            if (
                fingerprint is None
                and len(report.embedder_fingerprints) > 1
                and report.codes == ("EMBEDDER_FINGERPRINT_MISMATCH",)
            ):
                raise QueryAlignmentError(
                    "UNALIGNED_MIXED_FINGERPRINTS",
                    f"cannot query across {len(report.embedder_fingerprints)} "
                    "mixed embedder spaces without explicit fingerprint "
                    "selection",
                )
            raise QueryAlignmentError(
                report.codes[0] if report.codes else "LEDGER_INVALID",
                "refusing query against unverified ledger "
                f"(status={report.status}: {','.join(report.codes)})",
            )

    with open_connection(ledger_path, readonly=True) as conn:
        fp_rows = conn.execute(
            "SELECT DISTINCT embedder_fingerprint_id FROM receipts "
            "ORDER BY embedder_fingerprint_id ASC;"
        ).fetchall()
        distinct_fps = [str(r[0]) for r in fp_rows]

        if fingerprint is None:
            if len(distinct_fps) > 1:
                raise QueryAlignmentError(
                    "UNALIGNED_MIXED_FINGERPRINTS",
                    f"cannot query across {len(distinct_fps)} mixed embedder "
                    "spaces without explicit fingerprint selection",
                )
            if len(distinct_fps) == 0:
                return QueryResult(
                    embedder_fingerprint_id="",
                    total_space_rows=0,
                    prefilter_matched_rows=0,
                    filters=clean_filters,
                    hits=(),
                )
            active_fp = distinct_fps[0]
        else:
            active_fp = fingerprint

        emb_row = conn.execute(
            "SELECT dim FROM embedders WHERE fingerprint_id = ?;",
            (active_fp,),
        ).fetchone()
        if emb_row is None:
            raise QueryAlignmentError(
                "EMBEDDER_FINGERPRINT_MISMATCH",
                f"embedder fingerprint {active_fp!r} is not registered",
            )
        dim = int(emb_row["dim"])
        q_vec = _validate_query_vector(query_vector, dim)

        # Count total rows in this single verified embedder space.
        total_row = conn.execute(
            "SELECT COUNT(*) FROM receipts "
            "WHERE embedder_fingerprint_id = ?;",
            (active_fp,),
        ).fetchone()
        total_space_rows = int(total_row[0])

        # Structured metadata prefilter in SQLite (stage 1) followed by
        # strict Python type verification (stage 2).
        where_clauses = ["r.embedder_fingerprint_id = ?"]
        params: list[Any] = [active_fp]
        for key, val in sorted(clean_filters.items()):
            # Double-quoted SQLite json_extract path escapes quotes safely.
            escaped_key = key.replace('"', '""')
            json_path = f'$."{escaped_key}"'
            if val is None:
                where_clauses.append("json_type(m.canonical_json, ?) = 'null'")
                params.append(json_path)
            elif isinstance(val, bool):
                where_clauses.append("json_type(m.canonical_json, ?) = ?")
                params.append(json_path)
                params.append("true" if val else "false")
            elif isinstance(val, (int, float, str)):
                where_clauses.append("json_extract(m.canonical_json, ?) = ?")
                params.append(json_path)
                params.append(val)
            else:
                # Complex list/object filter: require key existence in SQLite,
                # exact typed match in Python.
                where_clauses.append(
                    "json_type(m.canonical_json, ?) IS NOT NULL"
                )
                params.append(json_path)

        sql = (
            "SELECT r.seq, r.receipt_id, r.blob_sha256, r.source_path, "
            "r.vector_blob, m.canonical_json AS meta_json "
            "FROM receipts r "
            "JOIN metadata_records m "
            "ON m.metadata_sha256 = r.metadata_sha256 "
            f"WHERE {' AND '.join(where_clauses)} "
            "ORDER BY r.seq ASC;"
        )
        candidate_rows = conn.execute(sql, params).fetchall()

    # Exact type-strict filter verification BEFORE scoring any vector.
    matched_rows: list[tuple[Any, dict[str, Any]]] = []
    for row in candidate_rows:
        meta_obj = strict_json_loads(str(row["meta_json"]))
        if not clean_filters or _matches_exact_filters(
            meta_obj, clean_filters
        ):
            matched_rows.append((row, meta_obj))

    candidate_blobs = [bytes(r["vector_blob"]) for r, _ in matched_rows]
    scores = _batch_cosine_scores(q_vec, candidate_blobs, use_numpy=use_numpy)

    scored = [
        (score, int(r["seq"]), r, meta_obj)
        for score, (r, meta_obj) in zip(scores, matched_rows)
    ]
    # Deterministic tie-breaking by seq ASC.
    scored.sort(key=lambda item: (-item[0], item[1]))

    hits = tuple(
        QueryHit(
            rank=rank_idx + 1,
            score=score,
            seq=seq,
            receipt_id=str(row["receipt_id"]),
            blob_sha256=str(row["blob_sha256"]),
            source_path=str(row["source_path"]),
            metadata=meta_obj,
        )
        for rank_idx, (score, seq, row, meta_obj) in enumerate(scored[:top_k])
    )
    return QueryResult(
        embedder_fingerprint_id=active_fp,
        total_space_rows=total_space_rows,
        prefilter_matched_rows=len(matched_rows),
        filters=clean_filters,
        hits=hits,
    )
