"""Fail-closed drift, corruption, and alignment collapse bisector.

Verifies append-only SQLite embedding ledgers, audits on-disk workspaces
against sealed blob and EXIF/header fingerprints, and diffs exported snapshots
with deterministic violation codes and row-level localization.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .canonical import (
    CanonicalJSONError,
    canonical_json_bytes,
    canonical_json_sha256,
    extract_metadata_schema,
    fingerprint_blob_bytes,
    sha256_bytes,
    strict_json_loads,
)
from .ledger import (
    DEFAULT_L2_TOL,
    DEFAULT_NORM_EPS,
    GENESIS_HASH,
    REQUIRED_TRIGGERS,
    EmbedderFingerprint,
    compute_anchor_id,
    compute_receipt_hash,
    open_connection,
)
from .npy_io import cosine_similarity, l2_norm, unpack_f32_vector

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_UNALIGNED = "UNALIGNED"

UNALIGNED_CODES = frozenset(
    {
        "EMBEDDER_FINGERPRINT_MISMATCH",
        "VECTOR_COLLAPSE",
        "ANCHOR_ALIGNMENT_COLLAPSE",
    }
)

_IMAGE_HEADER_COMPARE_KEYS: tuple[str, ...] = (
    "format",
    "width",
    "height",
    "bit_depth",
    "color_type",
    "precision",
    "components",
    "compression",
    "filter_method",
    "interlace",
    "top_down",
    "bpp",
    "codec",
)


@dataclass(frozen=True)
class AuditFinding:
    """Single pinpointed integrity, drift, or alignment finding.

    Attributes:
        code: Machine-readable violation code
            (e.g. ``"EXIF_ORIENTATION_DRIFT"``).
        severity: Classification severity: ``"FAIL"`` or ``"UNALIGNED"``.
        message: Human-readable explanation of the violation.
        seq: Optional receipt sequence number where the violation occurred.
        receipt_id: Optional receipt identifier linked to the violation.
        source_path: Optional logical relative path linked to the violation.
        details: Optional structured diagnostic metadata dictionary.
    """

    code: str
    severity: str
    message: str
    seq: int | None = None
    receipt_id: str | None = None
    source_path: str | None = None
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this finding to a compact JSON-ready dictionary.

        Returns:
            Dictionary including optional fields only when present.
        """
        out: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
        }
        if self.seq is not None:
            out["seq"] = self.seq
        if self.receipt_id is not None:
            out["receipt_id"] = self.receipt_id
        if self.source_path is not None:
            out["source_path"] = self.source_path
        if self.details:
            out["details"] = self.details
        return out


@dataclass(frozen=True)
class AuditReport:
    """Structured fail-closed verification or workspace audit report.

    Attributes:
        status: Overall verdict: ``"PASS"``, ``"FAIL"``, or ``"UNALIGNED"``.
        receipt_count: Total receipt rows inspected in the ledger.
        embedder_fingerprints: Sorted tuple of distinct embedder IDs observed.
        findings: Tuple of pinpointed ``AuditFinding`` entries.
        elapsed_ms: Wall-clock runtime of the verification in milliseconds.
    """

    status: str
    receipt_count: int
    embedder_fingerprints: tuple[str, ...]
    findings: tuple[AuditFinding, ...]
    elapsed_ms: float

    @property
    def passed(self) -> bool:
        """Return ``True`` only when ``status == "PASS"``.

        Returns:
            Boolean pass indicator.
        """
        return self.status == STATUS_PASS

    @property
    def codes(self) -> tuple[str, ...]:
        """Return sorted unique violation codes across ``findings``.

        Returns:
            Sorted tuple of distinct violation code strings.
        """
        return tuple(sorted({f.code for f in self.findings}))

    def to_dict(self) -> dict[str, Any]:
        """Serialize this audit report to a JSON-ready dictionary.

        Returns:
            Dictionary containing status, counts, codes, timing, and findings.
        """
        return {
            "codes": list(self.codes),
            "elapsed_ms": round(self.elapsed_ms, 3),
            "embedder_fingerprints": list(self.embedder_fingerprints),
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
            "passed": self.passed,
            "receipt_count": self.receipt_count,
            "status": self.status,
        }


def _classify_status(findings: list[AuditFinding]) -> str:
    """Classify overall audit verdict from a list of findings.

    Args:
        findings: Findings collected during verification or workspace audit.

    Returns:
        ``"PASS"`` if empty, ``"FAIL"`` if any hard integrity or drift finding
        is present, or ``"UNALIGNED"`` if only alignment warnings occur.
    """
    if not findings:
        return STATUS_PASS
    for f in findings:
        if f.severity == STATUS_FAIL or f.code not in UNALIGNED_CODES:
            return STATUS_FAIL
    return STATUS_UNALIGNED


def _finding(
    code: str,
    message: str,
    *,
    seq: int | None = None,
    receipt_id: str | None = None,
    source_path: str | None = None,
    details: dict[str, Any] | None = None,
) -> AuditFinding:
    """Create an ``AuditFinding`` with severity derived from ``code``.

    Args:
        code: Machine-readable violation code.
        message: Human-readable explanation.
        seq: Optional receipt sequence number.
        receipt_id: Optional receipt identifier.
        source_path: Optional logical relative path.
        details: Optional diagnostic metadata dictionary.

    Returns:
        Constructed ``AuditFinding`` instance.
    """
    severity = STATUS_UNALIGNED if code in UNALIGNED_CODES else STATUS_FAIL
    return AuditFinding(
        code=code,
        severity=severity,
        message=message,
        seq=seq,
        receipt_id=receipt_id,
        source_path=source_path,
        details=details,
    )


def _pairwise_cosine_stats(
    vectors: list[tuple[float, ...]],
    *,
    max_pairs: int = 2048,
) -> tuple[float, float, int]:
    """Compute exact or deterministically sampled pairwise cosine statistics.

    Uses all pairs when ``n * (n - 1) // 2 <= max_pairs``; otherwise samples
    ``max_pairs`` unique pairs using ``random.Random(0)`` for determinism.

    Args:
        vectors: List of distinct-blob float32 vector tuples.
        max_pairs: Maximum number of unordered pairs to evaluate.

    Returns:
        Tuple of ``(mean_cosine, std_cosine, pair_count)``.
    """
    n = len(vectors)
    total_pairs = n * (n - 1) // 2
    cosines: list[float] = []
    if total_pairs <= max_pairs:
        for i in range(n):
            vi = vectors[i]
            for j in range(i + 1, n):
                cosines.append(cosine_similarity(vi, vectors[j]))
    else:
        rng = random.Random(0)
        seen: set[tuple[int, int]] = set()
        while len(seen) < max_pairs:
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i == j:
                continue
            pair = (i, j) if i < j else (j, i)
            if pair in seen:
                continue
            seen.add(pair)
            cosines.append(
                cosine_similarity(vectors[pair[0]], vectors[pair[1]])
            )

    mean_c = math.fsum(cosines) / len(cosines)
    var_c = math.fsum((c - mean_c) ** 2 for c in cosines) / len(cosines)
    return mean_c, math.sqrt(max(0.0, var_c)), len(cosines)


def verify_ledger(
    ledger_path: str | Path,
    *,
    expected_fingerprint: str | None = None,
    filter_fingerprint: str | None = None,
    allow_mixed_fingerprints: bool = False,
    check_metadata_schema: bool = True,
    expected_schema: dict[str, str] | None = None,
    norm_eps: float = DEFAULT_NORM_EPS,
    norm_tol: float = DEFAULT_L2_TOL,
    min_collapse_samples: int = 3,
    collapse_mean_threshold: float = 0.995,
    collapse_std_threshold: float = 0.005,
) -> AuditReport:
    """Verify ledger triggers, chain, FKs, vectors, schema, and collapse.

    Args:
        ledger_path: Path to the SQLite ledger database.
        expected_fingerprint: Optional fingerprint ID required on all receipts.
        filter_fingerprint: Optional fingerprint ID scoping schema, collapse,
            and anchor checks.
        allow_mixed_fingerprints: If ``True``, suppress mixed-space findings
            when ``expected_fingerprint`` is ``None``.
        check_metadata_schema: If ``True``, flag metadata schema drift against
            the first row baseline (or ``expected_schema``).
        expected_schema: Optional explicit ``{field: type_name}`` schema map.
        norm_eps: Minimum non-zero L2 norm threshold.
        norm_tol: Unit-norm tolerance enforced for ``norm_mode == "l2"``.
        min_collapse_samples: Minimum distinct blobs needed to run pairwise
            collapse detection.
        collapse_mean_threshold: Mean cosine threshold for collapse alert.
        collapse_std_threshold: Std-dev cosine threshold for collapse alert.

    Returns:
        Fail-closed ``AuditReport`` with verdict ``PASS``, ``FAIL``, or
        ``UNALIGNED``.
    """
    t0 = time.perf_counter()
    findings: list[AuditFinding] = []
    db_path = Path(ledger_path)
    if not db_path.is_file():
        findings.append(
            _finding(
                "CHAIN_TAMPER", f"ledger database does not exist: {db_path}"
            )
        )
        return AuditReport(
            status=STATUS_FAIL,
            receipt_count=0,
            embedder_fingerprints=(),
            findings=tuple(findings),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    with open_connection(db_path, readonly=True) as conn:
        # 1. Verify immutability triggers.
        trg_rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'trigger';"
        ).fetchall()
        trgs = {str(r["name"]): str(r["sql"] or "") for r in trg_rows}
        for req_name in REQUIRED_TRIGGERS:
            sql = trgs.get(req_name)
            if sql is None or "RAISE(ABORT" not in sql.upper():
                findings.append(
                    _finding(
                        "TRIGGER_MISSING",
                        f"required immutability trigger {req_name!r} "
                        "is missing or altered",
                        details={"trigger": req_name},
                    )
                )

        # 2. Foreign key check.
        fk_rows = conn.execute("PRAGMA foreign_key_check;").fetchall()
        for fk in fk_rows:
            table_name = str(fk[0])
            rowid = int(fk[1])
            parent = str(fk[2])
            findings.append(
                _finding(
                    "ORPHAN_VECTOR",
                    f"foreign key violation in {table_name} "
                    f"rowid={rowid} -> missing {parent}",
                    details={
                        "table": table_name,
                        "rowid": rowid,
                        "parent": parent,
                    },
                )
            )

        # 3. Load and verify embedders, blobs, metadata, receipts, anchors.
        embedders_by_id: dict[str, dict[str, Any]] = {}
        emb_rows = conn.execute(
            "SELECT * FROM embedders ORDER BY fingerprint_id ASC;"
        ).fetchall()
        for row in emb_rows:
            fp_id = str(row["fingerprint_id"])
            embedders_by_id[fp_id] = dict(row)
            try:
                fp_obj = EmbedderFingerprint(
                    model_id=str(row["model_id"]),
                    model_revision=str(row["model_revision"]),
                    preprocess_sha256=str(row["preprocess_sha256"]),
                    dtype=str(row["dtype"]),
                    dim=int(row["dim"]),
                    norm_mode=str(row["norm_mode"]),
                    device_arch=str(row["device_arch"]),
                )
                recomputed_id = fp_obj.fingerprint_id
                expected_canon = canonical_json_bytes(
                    fp_obj.to_dict()
                ).decode("utf-8")
            except Exception as exc:
                findings.append(
                    _finding(
                        "CHAIN_TAMPER",
                        f"invalid embedder row {fp_id!r}: {exc}",
                        details={"fingerprint_id": fp_id},
                    )
                )
                continue
            if (
                recomputed_id != fp_id
                or str(row["canonical_json"]) != expected_canon
            ):
                findings.append(
                    _finding(
                        "CHAIN_TAMPER",
                        f"embedder row {fp_id!r} tampered "
                        f"(recomputed {recomputed_id!r})",
                        details={
                            "fingerprint_id": fp_id,
                            "recomputed_id": recomputed_id,
                        },
                    )
                )

        blobs_by_sha: dict[str, dict[str, Any]] = {}
        blob_rows = conn.execute(
            "SELECT * FROM blobs ORDER BY blob_sha256 ASC;"
        ).fetchall()
        for row in blob_rows:
            bsha = str(row["blob_sha256"])
            blobs_by_sha[bsha] = dict(row)
            try:
                sinfo = strict_json_loads(str(row["structural_info_json"]))
                recomputed_sfp = canonical_json_sha256(sinfo)
            except CanonicalJSONError as exc:
                findings.append(
                    _finding(
                        "CHAIN_TAMPER",
                        f"corrupt structural_info_json for blob {bsha}: {exc}",
                        details={"blob_sha256": bsha},
                    )
                )
                continue
            if recomputed_sfp != str(row["structural_fingerprint"]):
                findings.append(
                    _finding(
                        "CHAIN_TAMPER",
                        f"blob {bsha} structural_fingerprint mismatch",
                        details={
                            "blob_sha256": bsha,
                            "stored": str(row["structural_fingerprint"]),
                            "recomputed": recomputed_sfp,
                        },
                    )
                )

        metas_by_sha: dict[str, dict[str, Any]] = {}
        parsed_meta_by_sha: dict[str, dict[str, Any]] = {}
        schema_by_meta_sha: dict[str, dict[str, str]] = {}
        meta_rows = conn.execute(
            "SELECT * FROM metadata_records ORDER BY metadata_sha256 ASC;"
        ).fetchall()
        for row in meta_rows:
            msha = str(row["metadata_sha256"])
            metas_by_sha[msha] = dict(row)
            try:
                parsed = strict_json_loads(str(row["canonical_json"]))
                if not isinstance(parsed, dict):
                    raise CanonicalJSONError("metadata root must be object")
                recomputed_bytes = canonical_json_bytes(parsed)
                recomputed_msha = sha256_bytes(recomputed_bytes)
                recomputed_schema = extract_metadata_schema(parsed)
                recomputed_sfp = canonical_json_sha256(recomputed_schema)
            except CanonicalJSONError as exc:
                findings.append(
                    _finding(
                        "CHAIN_TAMPER",
                        f"invalid metadata canonical_json for {msha}: {exc}",
                        details={"metadata_sha256": msha},
                    )
                )
                continue
            if (
                recomputed_msha != msha
                or recomputed_sfp != str(row["schema_fingerprint"])
                or recomputed_bytes.decode("utf-8")
                != str(row["canonical_json"])
            ):
                findings.append(
                    _finding(
                        "CHAIN_TAMPER",
                        f"metadata record {msha} tampered "
                        f"(recomputed {recomputed_msha})",
                        details={
                            "metadata_sha256": msha,
                            "recomputed": recomputed_msha,
                        },
                    )
                )
            else:
                parsed_meta_by_sha[msha] = parsed
                schema_by_meta_sha[msha] = recomputed_schema

        receipt_rows = conn.execute(
            "SELECT * FROM receipts ORDER BY seq ASC;"
        ).fetchall()
        anchor_rows = conn.execute(
            "SELECT * FROM anchor_pairs ORDER BY anchor_id ASC;"
        ).fetchall()

    # 4. Walk receipt chain sequentially and check all bindings and vectors.
    referenced_blobs: set[str] = set()
    referenced_metas: set[str] = set()
    distinct_fps: set[str] = set()
    vectors_by_fp_blob: dict[str, dict[str, tuple[float, ...]]] = {}
    vectors_for_collapse: dict[str, dict[str, tuple[float, ...]]] = {}
    baseline_schema_by_fp: dict[str, dict[str, str]] = {}

    expected_seq = 1
    expected_prev = GENESIS_HASH

    for row in receipt_rows:
        seq = int(row["seq"])
        rid = str(row["receipt_id"])
        src = str(row["source_path"])
        bsha = str(row["blob_sha256"])
        sfp = str(row["structural_fingerprint"])
        msha = str(row["metadata_sha256"])
        fp_id = str(row["embedder_fingerprint_id"])
        vsha = str(row["vector_sha256"])
        vdim = int(row["vector_dim"])
        vnorm_stored = float(row["vector_l2_norm"])
        vblob = bytes(row["vector_blob"])

        referenced_blobs.add(bsha)
        referenced_metas.add(msha)
        distinct_fps.add(fp_id)

        if seq != expected_seq:
            findings.append(
                _finding(
                    "CHAIN_TAMPER",
                    "non-contiguous receipt sequence: "
                    f"expected seq {expected_seq}, got {seq}",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                )
            )
            expected_seq = seq

        if str(row["prev_hash"]) != expected_prev:
            findings.append(
                _finding(
                    "CHAIN_TAMPER",
                    f"prev_hash link broken at seq {seq}",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                    details={
                        "expected_prev_hash": expected_prev,
                        "actual_prev_hash": str(row["prev_hash"]),
                    },
                )
            )

        recomputed_entry = compute_receipt_hash(
            seq=seq,
            prev_hash=str(row["prev_hash"]),
            blob_sha256=bsha,
            structural_fingerprint=sfp,
            metadata_sha256=msha,
            embedder_fingerprint_id=fp_id,
            vector_sha256=vsha,
            vector_dim=vdim,
            source_path=src,
        )
        if recomputed_entry != str(row["entry_hash"]) or rid != str(
            row["entry_hash"]
        ):
            findings.append(
                _finding(
                    "CHAIN_TAMPER",
                    f"entry_hash tamper detected at seq {seq}",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                    details={
                        "stored": str(row["entry_hash"]),
                        "recomputed": recomputed_entry,
                    },
                )
            )

        actual_vsha = sha256_bytes(vblob)
        if actual_vsha != vsha:
            findings.append(
                _finding(
                    "CHAIN_TAMPER",
                    f"vector_blob bytes do not match vector_sha256 "
                    f"at seq {seq}",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                    details={
                        "expected_vector_sha256": vsha,
                        "actual_vector_sha256": actual_vsha,
                    },
                )
            )

        expected_prev = str(row["entry_hash"])
        expected_seq += 1

        # Orphan reference checks.
        blob_rec = blobs_by_sha.get(bsha)
        if blob_rec is None:
            findings.append(
                _finding(
                    "ORPHAN_VECTOR",
                    f"receipt seq {seq} references missing blob {bsha}",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                )
            )
        elif str(blob_rec["structural_fingerprint"]) != sfp:
            findings.append(
                _finding(
                    "CHAIN_TAMPER",
                    f"receipt seq {seq} structural_fingerprint diverges "
                    "from blobs table",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                )
            )

        if msha not in metas_by_sha:
            findings.append(
                _finding(
                    "ORPHAN_VECTOR",
                    f"receipt seq {seq} references missing metadata {msha}",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                )
            )

        emb_rec = embedders_by_id.get(fp_id)
        if emb_rec is None:
            findings.append(
                _finding(
                    "ORPHAN_VECTOR",
                    f"receipt seq {seq} references missing embedder {fp_id}",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                )
            )
            continue

        # Vector numerical invariants.
        emb_dim = int(emb_rec["dim"])
        emb_norm_mode = str(emb_rec["norm_mode"])
        if vdim != emb_dim or len(vblob) != emb_dim * 4:
            findings.append(
                _finding(
                    "VECTOR_DIM_MISMATCH",
                    f"receipt seq {seq} dim/bytes mismatch: "
                    f"embedder dim={emb_dim}, receipt dim={vdim}, "
                    f"blob bytes={len(vblob)}",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                )
            )
        else:
            vec = unpack_f32_vector(vblob)
            if any(not math.isfinite(x) for x in vec):
                findings.append(
                    _finding(
                        "VECTOR_NAN_INF",
                        f"receipt seq {seq} vector contains NaN or Inf",
                        seq=seq,
                        receipt_id=rid,
                        source_path=src,
                    )
                )
            else:
                norm = l2_norm(vec)
                if not math.isfinite(norm):
                    findings.append(
                        _finding(
                            "VECTOR_NAN_INF",
                            f"receipt seq {seq} vector L2 norm is non-finite",
                            seq=seq,
                            receipt_id=rid,
                            source_path=src,
                        )
                    )
                elif norm <= norm_eps:
                    findings.append(
                        _finding(
                            "VECTOR_ZERO_NORM",
                            f"receipt seq {seq} vector L2 norm "
                            f"{norm:.6e} <= eps {norm_eps:.6e}",
                            seq=seq,
                            receipt_id=rid,
                            source_path=src,
                        )
                    )
                else:
                    if emb_norm_mode == "l2" and abs(norm - 1.0) > norm_tol:
                        findings.append(
                            _finding(
                                "VECTOR_NORM_DRIFT",
                                f"receipt seq {seq} norm {norm:.8f} drifts "
                                f"outside l2 tolerance {norm_tol}",
                                seq=seq,
                                receipt_id=rid,
                                source_path=src,
                                details={"norm": norm, "norm_tol": norm_tol},
                            )
                        )
                    elif abs(norm - vnorm_stored) > max(norm_tol, 1e-4):
                        findings.append(
                            _finding(
                                "VECTOR_NORM_DRIFT",
                                f"receipt seq {seq} stored norm "
                                f"{vnorm_stored:.8f} != computed {norm:.8f}",
                                seq=seq,
                                receipt_id=rid,
                                source_path=src,
                                details={
                                    "stored_norm": vnorm_stored,
                                    "computed_norm": norm,
                                },
                            )
                        )
                    vectors_by_fp_blob.setdefault(fp_id, {})[bsha] = vec
                    vectors_for_collapse.setdefault(fp_id, {})[bsha] = vec

        # Fingerprint expectation check.
        if expected_fingerprint is not None and fp_id != expected_fingerprint:
            findings.append(
                _finding(
                    "EMBEDDER_FINGERPRINT_MISMATCH",
                    f"receipt seq {seq} uses embedder {fp_id}, "
                    f"expected {expected_fingerprint}",
                    seq=seq,
                    receipt_id=rid,
                    source_path=src,
                    details={
                        "expected": expected_fingerprint,
                        "actual": fp_id,
                    },
                )
            )

        # Metadata schema drift check (scoped to filter_fingerprint if set).
        if check_metadata_schema and (
            filter_fingerprint is None or fp_id == filter_fingerprint
        ):
            rec_schema = schema_by_meta_sha.get(msha)
            if rec_schema is not None:
                target_schema = expected_schema
                if target_schema is None:
                    target_schema = baseline_schema_by_fp.setdefault(
                        fp_id, rec_schema
                    )
                if rec_schema != target_schema:
                    missing_keys = sorted(
                        set(target_schema) - set(rec_schema)
                    )
                    extra_keys = sorted(set(rec_schema) - set(target_schema))
                    type_changes = {
                        k: {
                            "expected": target_schema[k],
                            "actual": rec_schema[k],
                        }
                        for k in sorted(set(target_schema) & set(rec_schema))
                        if target_schema[k] != rec_schema[k]
                    }
                    findings.append(
                        _finding(
                            "METADATA_SCHEMA_DRIFT",
                            f"receipt seq {seq} metadata schema drifted "
                            "from baseline",
                            seq=seq,
                            receipt_id=rid,
                            source_path=src,
                            details={
                                "missing_keys": missing_keys,
                                "extra_keys": extra_keys,
                                "type_changes": type_changes,
                            },
                        )
                    )

    # 5. Unreferenced blobs and unreferenced metadata records.
    for bsha in sorted(set(blobs_by_sha) - referenced_blobs):
        findings.append(
            _finding(
                "ORPHAN_VECTOR",
                f"blob {bsha} exists in blobs table with zero referencing "
                "receipts",
                details={"blob_sha256": bsha},
            )
        )
    for msha in sorted(set(metas_by_sha) - referenced_metas):
        findings.append(
            _finding(
                "ORPHAN_METADATA",
                f"metadata record {msha} exists with zero referencing "
                "receipts",
                details={"metadata_sha256": msha},
            )
        )

    # 6. Mixed embedder fingerprint check (when not explicitly allowed).
    if (
        expected_fingerprint is None
        and not allow_mixed_fingerprints
        and len(distinct_fps) > 1
    ):
        findings.append(
            _finding(
                "EMBEDDER_FINGERPRINT_MISMATCH",
                f"ledger mixes {len(distinct_fps)} distinct embedder "
                "fingerprints without isolation",
                details={"fingerprints": sorted(distinct_fps)},
            )
        )

    # 7. Vector collapse check per embedder space.
    fps_to_check = (
        [filter_fingerprint]
        if filter_fingerprint is not None
        else sorted(vectors_for_collapse.keys())
    )
    for fp_id in fps_to_check:
        blob_vecs = vectors_for_collapse.get(fp_id, {})
        distinct_vecs = [blob_vecs[k] for k in sorted(blob_vecs)]
        if len(distinct_vecs) >= min_collapse_samples:
            mean_c, std_c, pair_count = _pairwise_cosine_stats(distinct_vecs)
            if (
                mean_c >= collapse_mean_threshold
                and std_c <= collapse_std_threshold
            ):
                findings.append(
                    _finding(
                        "VECTOR_COLLAPSE",
                        f"embedder {fp_id} vectors collapsed: "
                        f"mean_cos={mean_c:.6f}, std_cos={std_c:.6f}",
                        details={
                            "fingerprint_id": fp_id,
                            "distinct_blobs": len(distinct_vecs),
                            "pairs_checked": pair_count,
                            "mean_cosine": round(mean_c, 6),
                            "std_cosine": round(std_c, 6),
                        },
                    )
                )

    # 8. Anchor integrity and alignment collapse check.
    for arow in anchor_rows:
        aid = str(arow["anchor_id"])
        pos_a = str(arow["pos_blob_a"])
        pos_b = str(arow["pos_blob_b"])
        neg_c = str(arow["neg_blob_c"])
        min_margin = float(arow["min_margin"])
        label = str(arow["label"])

        recomputed_aid = compute_anchor_id(
            pos_blob_a=pos_a,
            pos_blob_b=pos_b,
            neg_blob_c=neg_c,
            min_margin=min_margin,
            label=label,
        )
        if recomputed_aid != aid:
            findings.append(
                _finding(
                    "CHAIN_TAMPER",
                    f"anchor_pairs row {aid} tampered "
                    f"(recomputed {recomputed_aid})",
                    details={
                        "anchor_id": aid,
                        "recomputed_anchor_id": recomputed_aid,
                    },
                )
            )
            continue

        for fp_id in fps_to_check:
            fp_vecs = vectors_by_fp_blob.get(fp_id, {})
            if (
                pos_a not in fp_vecs
                or pos_b not in fp_vecs
                or neg_c not in fp_vecs
            ):
                findings.append(
                    _finding(
                        "ANCHOR_ALIGNMENT_COLLAPSE",
                        f"anchor {aid} missing one or more blob vectors "
                        f"under embedder {fp_id}",
                        details={
                            "anchor_id": aid,
                            "fingerprint_id": fp_id,
                            "label": label,
                        },
                    )
                )
                continue
            sim_pos = cosine_similarity(fp_vecs[pos_a], fp_vecs[pos_b])
            sim_neg = cosine_similarity(fp_vecs[pos_a], fp_vecs[neg_c])
            margin = sim_pos - sim_neg
            if margin < min_margin:
                findings.append(
                    _finding(
                        "ANCHOR_ALIGNMENT_COLLAPSE",
                        f"anchor {aid} ({label or 'unlabeled'}) "
                        f"margin {margin:.6f} < min_margin {min_margin:.6f}",
                        details={
                            "anchor_id": aid,
                            "fingerprint_id": fp_id,
                            "label": label,
                            "sim_pos": round(sim_pos, 6),
                            "sim_neg": round(sim_neg, 6),
                            "margin": round(margin, 6),
                            "min_margin": min_margin,
                        },
                    )
                )

    status = _classify_status(findings)
    return AuditReport(
        status=status,
        receipt_count=len(receipt_rows),
        embedder_fingerprints=tuple(sorted(distinct_fps)),
        findings=tuple(findings),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def audit_workspace(
    ledger_path: str | Path,
    root_dir: str | Path,
    *,
    expected_fingerprint: str | None = None,
    filter_fingerprint: str | None = None,
    allow_mixed_fingerprints: bool = False,
    check_metadata_schema: bool = True,
    expected_schema: dict[str, str] | None = None,
) -> AuditReport:
    """Audit on-disk workspace blobs against a verified ledger.

    Checks file presence, EXIF orientation, image headers, and raw SHA-256
    bytes against the latest sealed receipt per ``(embedder, source_path)``.

    Args:
        ledger_path: Path to the SQLite ledger database.
        root_dir: Workspace directory containing relative ``source_path``
            files.
        expected_fingerprint: Optional fingerprint ID required on all receipts.
        filter_fingerprint: Optional fingerprint ID scoping the audit.
        allow_mixed_fingerprints: If ``True``, allow multiple embedder spaces.
        check_metadata_schema: If ``True``, enforce metadata schema baseline.
        expected_schema: Optional explicit ``{field: type_name}`` schema map.

    Returns:
        Combined ledger and workspace ``AuditReport``.
    """
    t0 = time.perf_counter()
    ledger_report = verify_ledger(
        ledger_path,
        expected_fingerprint=expected_fingerprint,
        filter_fingerprint=filter_fingerprint,
        allow_mixed_fingerprints=allow_mixed_fingerprints,
        check_metadata_schema=check_metadata_schema,
        expected_schema=expected_schema,
    )
    findings: list[AuditFinding] = list(ledger_report.findings)
    root = Path(root_dir)

    if Path(ledger_path).is_file():
        with open_connection(ledger_path, readonly=True) as conn:
            if filter_fingerprint is not None:
                rows = conn.execute(
                    """
                    SELECT r.seq, r.receipt_id, r.blob_sha256, r.source_path,
                           r.embedder_fingerprint_id, b.modality,
                           b.structural_info_json
                    FROM receipts r
                    LEFT JOIN blobs b ON b.blob_sha256 = r.blob_sha256
                    WHERE r.embedder_fingerprint_id = ?
                    ORDER BY r.seq ASC;
                    """,
                    (filter_fingerprint,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT r.seq, r.receipt_id, r.blob_sha256, r.source_path,
                           r.embedder_fingerprint_id, b.modality,
                           b.structural_info_json
                    FROM receipts r
                    LEFT JOIN blobs b ON b.blob_sha256 = r.blob_sha256
                    ORDER BY r.seq ASC;
                    """
                ).fetchall()

        # Keep latest receipt per (embedder, source_path) for non-empty source
        # paths so append-only re-ingestions audit against the latest state.
        selected_rows: list[Any] = []
        latest_by_src: dict[tuple[str, str], Any] = {}
        for row in rows:
            src = str(row["source_path"])
            if not src:
                selected_rows.append(row)
            else:
                latest_by_src[
                    (str(row["embedder_fingerprint_id"]), src)
                ] = row
        selected_rows.extend(
            sorted(latest_by_src.values(), key=lambda r: int(r["seq"]))
        )

        for row in selected_rows:
            seq = int(row["seq"])
            rid = str(row["receipt_id"])
            src = str(row["source_path"])
            expected_sha = str(row["blob_sha256"])
            modality = row["modality"]
            stored_struct_raw = row["structural_info_json"]

            if not src:
                findings.append(
                    _finding(
                        "MISSING_BLOB_ON_DISK",
                        f"receipt seq {seq} has empty source_path and cannot "
                        "be audited on disk",
                        seq=seq,
                        receipt_id=rid,
                        source_path=src,
                    )
                )
                continue

            disk_path = root / src
            if not disk_path.is_file():
                findings.append(
                    _finding(
                        "MISSING_BLOB_ON_DISK",
                        f"blob file missing on disk: {src}",
                        seq=seq,
                        receipt_id=rid,
                        source_path=src,
                        details={
                            "expected_path": str(disk_path),
                            "expected_sha256": expected_sha,
                        },
                    )
                )
                continue

            disk_bytes = disk_path.read_bytes()
            if modality is None or stored_struct_raw is None:
                continue

            disk_sha, _disk_sfp, disk_info = fingerprint_blob_bytes(
                disk_bytes, str(modality)
            )
            try:
                stored_info = strict_json_loads(str(stored_struct_raw))
            except CanonicalJSONError:
                stored_info = {}

            if str(modality) == "image" and isinstance(stored_info, dict):
                old_orient = stored_info.get("exif_orientation")
                new_orient = disk_info.get("exif_orientation")
                if old_orient != new_orient:
                    findings.append(
                        _finding(
                            "EXIF_ORIENTATION_DRIFT",
                            f"EXIF orientation drifted for {src}: "
                            f"{old_orient!r} -> {new_orient!r}",
                            seq=seq,
                            receipt_id=rid,
                            source_path=src,
                            details={
                                "expected_orientation": old_orient,
                                "actual_orientation": new_orient,
                            },
                        )
                    )

                changed_header: dict[str, dict[str, Any]] = {}
                for key in _IMAGE_HEADER_COMPARE_KEYS:
                    if key in stored_info or key in disk_info:
                        if stored_info.get(key) != disk_info.get(key):
                            changed_header[key] = {
                                "expected": stored_info.get(key),
                                "actual": disk_info.get(key),
                            }
                if changed_header:
                    changed_csv = ", ".join(sorted(changed_header))
                    findings.append(
                        _finding(
                            "IMAGE_HEADER_DRIFT",
                            f"image header drifted for {src}: {changed_csv}",
                            seq=seq,
                            receipt_id=rid,
                            source_path=src,
                            details={"changed_fields": changed_header},
                        )
                    )

            if disk_sha != expected_sha:
                findings.append(
                    _finding(
                        "BLOB_BYTES_DRIFT",
                        f"on-disk bytes drifted for {src}",
                        seq=seq,
                        receipt_id=rid,
                        source_path=src,
                        details={
                            "expected_sha256": expected_sha,
                            "actual_sha256": disk_sha,
                        },
                    )
                )

    status = _classify_status(findings)
    return AuditReport(
        status=status,
        receipt_count=ledger_report.receipt_count,
        embedder_fingerprints=ledger_report.embedder_fingerprints,
        findings=tuple(findings),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def diff_snapshots(
    snapshot_a: str | Path, snapshot_b: str | Path
) -> dict[str, Any]:
    """Compare two verified snapshots and report embedder and row-level drift.

    Verifies both snapshots independently before diffing. Flags
    ``EMBEDDER_FINGERPRINT_MISMATCH`` if the two snapshots belong to different
    embedder spaces.

    Args:
        snapshot_a: Path to the baseline snapshot directory.
        snapshot_b: Path to the comparison snapshot directory.

    Returns:
        Structured dictionary containing status, added/removed keys, changed
        rows with cosine deltas, findings, and elapsed timing.
    """
    from .snapshot import load_snapshot_rows, verify_snapshot

    t0 = time.perf_counter()
    ver_a = verify_snapshot(snapshot_a)
    ver_b = verify_snapshot(snapshot_b)
    findings: list[AuditFinding] = []

    if not ver_a.passed:
        findings.append(
            _finding(
                "CHAIN_TAMPER",
                f"snapshot_a failed verification: {', '.join(ver_a.codes)}",
                details={
                    "snapshot": str(snapshot_a),
                    "errors": list(ver_a.codes),
                },
            )
        )
    if not ver_b.passed:
        findings.append(
            _finding(
                "CHAIN_TAMPER",
                f"snapshot_b failed verification: {', '.join(ver_b.codes)}",
                details={
                    "snapshot": str(snapshot_b),
                    "errors": list(ver_b.codes),
                },
            )
        )
    if findings:
        return {
            "status": _classify_status(findings),
            "passed": False,
            "codes": sorted({f.code for f in findings}),
            "findings": [f.to_dict() for f in findings],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    manifest_a, rows_a, vecs_a = load_snapshot_rows(snapshot_a)
    manifest_b, rows_b, vecs_b = load_snapshot_rows(snapshot_b)

    fp_a = str(manifest_a["embedder_fingerprint_id"])
    fp_b = str(manifest_b["embedder_fingerprint_id"])
    if fp_a != fp_b:
        findings.append(
            _finding(
                "EMBEDDER_FINGERPRINT_MISMATCH",
                "snapshots use incompatible embedder fingerprints: "
                f"{fp_a} vs {fp_b}",
                details={
                    "snapshot_a_fingerprint": fp_a,
                    "snapshot_b_fingerprint": fp_b,
                },
            )
        )

    def _index_rows(
        rows: list[dict[str, Any]], vecs: list[tuple[float, ...]]
    ) -> dict[str, tuple[dict[str, Any], tuple[float, ...]]]:
        """Index snapshot rows by unique source path or disambiguated seq."""
        counts: dict[str, int] = {}
        for r in rows:
            base = str(r["source_path"] or r["receipt_id"])
            counts[base] = counts.get(base, 0) + 1
        indexed: dict[str, tuple[dict[str, Any], tuple[float, ...]]] = {}
        for i, r in enumerate(rows):
            base = str(r["source_path"] or r["receipt_id"])
            key = base if counts[base] == 1 else f"{base}#seq={r['seq']}"
            indexed[key] = (r, vecs[i])
        return indexed

    map_a = _index_rows(rows_a, vecs_a)
    map_b = _index_rows(rows_b, vecs_b)

    added = sorted(set(map_b) - set(map_a))
    removed = sorted(set(map_a) - set(map_b))
    changed_rows: list[dict[str, Any]] = []

    for key in sorted(set(map_a) & set(map_b)):
        ra, va = map_a[key]
        rb, vb = map_b[key]
        diffs: list[str] = []
        if ra["blob_sha256"] != rb["blob_sha256"]:
            diffs.append("blob_sha256")
        if ra["structural_fingerprint"] != rb["structural_fingerprint"]:
            diffs.append("structural_fingerprint")
        if ra["metadata_sha256"] != rb["metadata_sha256"]:
            diffs.append("metadata_sha256")
        if ra["vector_sha256"] != rb["vector_sha256"]:
            diffs.append("vector_sha256")
        if diffs:
            entry: dict[str, Any] = {"key": key, "changed_fields": diffs}
            if len(va) == len(vb):
                entry["cosine_similarity"] = round(
                    cosine_similarity(va, vb), 6
                )
            changed_rows.append(entry)

    status = _classify_status(findings)
    identical = manifest_a["snapshot_sha256"] == manifest_b["snapshot_sha256"]
    return {
        "status": status,
        "passed": status == STATUS_PASS,
        "codes": sorted({f.code for f in findings}),
        "snapshot_a_sha256": manifest_a["snapshot_sha256"],
        "snapshot_b_sha256": manifest_b["snapshot_sha256"],
        "identical_snapshots": identical,
        "added_keys": added,
        "removed_keys": removed,
        "changed_rows": changed_rows,
        "findings": [f.to_dict() for f in findings],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
