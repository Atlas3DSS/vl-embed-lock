"""Monotonic Commit-or-Keep atomic snapshot export, verification, and rollback.

Exports verified single-space embedding ledgers into byte-deterministic
directories containing ``embeddings.npy`` (v1.0 ``<f4``),
``aligned_rows.jsonl``, ``manifest.json``, and ``SHA256SUMS.txt``. Staged
writes are fsynced and independently verified before ``current`` is atomically
replaced, keeping ``previous`` intact for instant rollback.
"""

from __future__ import annotations

import math
import os
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit import (
    STATUS_FAIL,
    STATUS_PASS,
    AuditFinding,
    audit_workspace,
    verify_ledger,
)
from .canonical import (
    CanonicalJSONError,
    canonical_json_bytes,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
    strict_json_loads,
)
from .ledger import (
    DEFAULT_L2_TOL,
    DEFAULT_NORM_EPS,
    LedgerError,
    open_connection,
)
from .npy_io import (
    NpyFormatError,
    l2_norm,
    read_npy_f32_rows,
    unpack_f32_vector,
    write_npy_v1_f32,
)

SNAPSHOT_FORMAT_VERSION = 1
REQUIRED_SNAPSHOT_FILES: tuple[str, ...] = (
    "aligned_rows.jsonl",
    "embeddings.npy",
    "manifest.json",
    "SHA256SUMS.txt",
)


class SnapshotError(LedgerError):
    """Raised when snapshot export, verification, or rollback fails."""


@dataclass(frozen=True)
class SnapshotExportResult:
    """Result of an atomic Commit-or-Keep snapshot export.

    Attributes:
        snapshot_dir: Filesystem path to the immutable snapshot directory.
        current_link: Filesystem path to the promoted ``current`` symlink.
        snapshot_sha256: Deterministic SHA-256 digest of the snapshot manifest.
        embedder_fingerprint_id: Single verified embedder space identifier.
        row_count: Number of exported embedding rows.
        vector_dim: Dimensionality of each exported float32 vector.
        manifest: Complete decoded ``manifest.json`` dictionary.
    """

    snapshot_dir: str
    current_link: str
    snapshot_sha256: str
    embedder_fingerprint_id: str
    row_count: int
    vector_dim: int
    manifest: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize export result fields to a JSON-ready dictionary.

        Returns:
            Dictionary describing the exported snapshot and manifest.
        """
        return {
            "current_link": self.current_link,
            "embedder_fingerprint_id": self.embedder_fingerprint_id,
            "manifest": self.manifest,
            "row_count": self.row_count,
            "snapshot_dir": self.snapshot_dir,
            "snapshot_sha256": self.snapshot_sha256,
            "vector_dim": self.vector_dim,
        }


@dataclass(frozen=True)
class SnapshotVerificationResult:
    """Result of independently verifying an exported snapshot directory.

    Attributes:
        passed: ``True`` if zero findings were detected.
        status: ``"PASS"`` when valid, otherwise ``"FAIL"``.
        snapshot_sha256: Snapshot manifest SHA-256 if readable, else ``None``.
        row_count: Row count declared in ``manifest.json`` (or 0 if missing).
        embedder_fingerprint_id: Embedder fingerprint ID if readable.
        findings: Tuple of ``AuditFinding`` violations discovered.
    """

    passed: bool
    status: str
    snapshot_sha256: str | None
    row_count: int
    embedder_fingerprint_id: str | None
    findings: tuple[AuditFinding, ...]

    @property
    def codes(self) -> tuple[str, ...]:
        """Return sorted unique violation codes from ``findings``.

        Returns:
            Sorted tuple of distinct violation code strings.
        """
        return tuple(sorted({f.code for f in self.findings}))

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot verification results to a JSON-ready dict.

        Returns:
            Dictionary with status, counts, codes, and detailed findings.
        """
        return {
            "codes": list(self.codes),
            "embedder_fingerprint_id": self.embedder_fingerprint_id,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
            "passed": self.passed,
            "row_count": self.row_count,
            "snapshot_sha256": self.snapshot_sha256,
            "status": self.status,
        }


def _fsync_file(path: Path) -> None:
    """Flush file data and metadata to durable storage via ``os.fsync``.

    Args:
        path: File path to fsync.
    """
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    """Flush directory entry updates to durable storage via ``os.fsync``.

    Args:
        path: Directory path to fsync.
    """
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_symlink_replace(link_path: Path, target_rel: str) -> None:
    """Atomically replace a symlink via temp symlink + ``os.replace``.

    Args:
        link_path: Destination symlink path to create or replace.
        target_rel: Relative symlink target string.
    """
    tmp_link = link_path.parent / (
        f".{link_path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    )
    try:
        os.symlink(target_rel, tmp_link)
        os.replace(tmp_link, link_path)
        _fsync_dir(link_path.parent)
    except Exception:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink(missing_ok=True)
        raise


def _compute_snapshot_sha256(manifest_core: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest of the manifest core dictionary.

    Args:
        manifest_core: Manifest dictionary excluding ``snapshot_sha256``.

    Returns:
        64-character lowercase hex SHA-256 digest.
    """
    return canonical_json_sha256(manifest_core)


def _fail_finding(
    code: str, message: str, *, details: dict[str, Any] | None = None
) -> AuditFinding:
    """Construct a ``FAIL``-severity ``AuditFinding`` helper.

    Args:
        code: Violation code identifier.
        message: Human-readable violation message.
        details: Optional structured diagnostic context.

    Returns:
        ``AuditFinding`` with ``severity="FAIL"``.
    """
    return AuditFinding(
        code=code, severity=STATUS_FAIL, message=message, details=details
    )


def verify_snapshot(
    snapshot_dir: str | Path,
    *,
    norm_eps: float = DEFAULT_NORM_EPS,
    norm_tol: float = DEFAULT_L2_TOL,
) -> SnapshotVerificationResult:
    """Independently verify snapshot checksums, manifest, `.npy`, and rows.

    Args:
        snapshot_dir: Path to an exported snapshot directory or symlink.
        norm_eps: Minimum L2 norm threshold below which vectors fail.
        norm_tol: Unit-norm tolerance enforced when ``norm_mode == "l2"``.

    Returns:
        ``SnapshotVerificationResult`` detailing pass status and findings.
    """
    snap = Path(snapshot_dir)
    findings: list[AuditFinding] = []
    if not snap.is_dir():
        findings.append(
            _fail_finding(
                "SNAPSHOT_MISSING", f"snapshot directory missing: {snap}"
            )
        )
        return SnapshotVerificationResult(
            passed=False,
            status=STATUS_FAIL,
            snapshot_sha256=None,
            row_count=0,
            embedder_fingerprint_id=None,
            findings=tuple(findings),
        )

    for fname in REQUIRED_SNAPSHOT_FILES:
        if not (snap / fname).is_file():
            findings.append(
                _fail_finding(
                    "SNAPSHOT_MISSING", f"missing required file: {fname}"
                )
            )
    if findings:
        return SnapshotVerificationResult(
            passed=False,
            status=STATUS_FAIL,
            snapshot_sha256=None,
            row_count=0,
            embedder_fingerprint_id=None,
            findings=tuple(findings),
        )

    # 1. Verify SHA256SUMS.txt.
    sums_lines = (
        (snap / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    )
    listed_sums: dict[str, str] = {}
    for line in sums_lines:
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            findings.append(
                _fail_finding(
                    "CHAIN_TAMPER", f"malformed SHA256SUMS line: {line!r}"
                )
            )
            continue
        digest, fname = parts
        listed_sums[fname] = digest

    expected_files = ("aligned_rows.jsonl", "embeddings.npy", "manifest.json")
    extra_sum_files = sorted(set(listed_sums) - set(expected_files))
    if extra_sum_files:
        findings.append(
            _fail_finding(
                "CHAIN_TAMPER",
                "unexpected entries in SHA256SUMS.txt: "
                f"{', '.join(extra_sum_files)}",
            )
        )

    for expected_file in expected_files:
        if expected_file not in listed_sums:
            findings.append(
                _fail_finding(
                    "CHAIN_TAMPER",
                    f"SHA256SUMS.txt missing entry for {expected_file}",
                )
            )
            continue
        actual_sha, _ = sha256_file(snap / expected_file)
        if actual_sha != listed_sums[expected_file]:
            findings.append(
                _fail_finding(
                    "CHAIN_TAMPER",
                    f"SHA-256 mismatch for {expected_file}",
                    details={
                        "expected": listed_sums[expected_file],
                        "actual": actual_sha,
                    },
                )
            )

    # 2. Parse manifest strictly.
    try:
        manifest = strict_json_loads((snap / "manifest.json").read_bytes())
        if not isinstance(manifest, dict):
            raise CanonicalJSONError("manifest root must be object")
    except CanonicalJSONError as exc:
        findings.append(
            _fail_finding("CHAIN_TAMPER", f"invalid manifest.json: {exc}")
        )
        return SnapshotVerificationResult(
            passed=False,
            status=STATUS_FAIL,
            snapshot_sha256=None,
            row_count=0,
            embedder_fingerprint_id=None,
            findings=tuple(findings),
        )

    req_manifest_keys = (
        "format_version",
        "embedder",
        "embedder_fingerprint_id",
        "row_count",
        "vector_dim",
        "vector_dtype",
        "ledger_tip_seq",
        "ledger_tip_hash",
        "files",
        "snapshot_sha256",
    )
    for k in req_manifest_keys:
        if k not in manifest:
            findings.append(
                _fail_finding(
                    "CHAIN_TAMPER", f"manifest.json missing key {k!r}"
                )
            )
    if findings:
        snap_sha_opt = str(manifest.get("snapshot_sha256") or "") or None
        fp_opt = str(manifest.get("embedder_fingerprint_id") or "") or None
        return SnapshotVerificationResult(
            passed=False,
            status=STATUS_FAIL,
            snapshot_sha256=snap_sha_opt,
            row_count=int(manifest.get("row_count", 0) or 0),
            embedder_fingerprint_id=fp_opt,
            findings=tuple(findings),
        )

    manifest_core = {
        k: v for k, v in manifest.items() if k != "snapshot_sha256"
    }
    recomputed_snap_sha = _compute_snapshot_sha256(manifest_core)
    if recomputed_snap_sha != manifest["snapshot_sha256"]:
        findings.append(
            _fail_finding(
                "CHAIN_TAMPER",
                "manifest snapshot_sha256 mismatch",
                details={
                    "stored": manifest["snapshot_sha256"],
                    "recomputed": recomputed_snap_sha,
                },
            )
        )

    emb_dict = manifest["embedder"]
    if (
        not isinstance(emb_dict, dict)
        or canonical_json_sha256(emb_dict)
        != manifest["embedder_fingerprint_id"]
    ):
        findings.append(
            _fail_finding(
                "EMBEDDER_FINGERPRINT_MISMATCH",
                "manifest embedder hash mismatch",
            )
        )

    # Verify manifest file entries.
    files_meta = manifest["files"]
    for fname in ("aligned_rows.jsonl", "embeddings.npy"):
        actual_sha, actual_size = sha256_file(snap / fname)
        entry = (
            files_meta.get(fname, {}) if isinstance(files_meta, dict) else {}
        )
        if (
            entry.get("sha256") != actual_sha
            or entry.get("bytes") != actual_size
        ):
            findings.append(
                _fail_finding(
                    "CHAIN_TAMPER",
                    f"manifest file record mismatch for {fname}",
                    details={
                        "expected": entry,
                        "actual": {
                            "sha256": actual_sha,
                            "bytes": actual_size,
                        },
                    },
                )
            )

    row_count = int(manifest["row_count"])
    vector_dim = int(manifest["vector_dim"])
    norm_mode = (
        str(emb_dict.get("norm_mode", "l2"))
        if isinstance(emb_dict, dict)
        else "l2"
    )

    # 3. Parse and validate embeddings.npy.
    try:
        (npy_rows, npy_dim), raw_rows = read_npy_f32_rows(
            snap / "embeddings.npy"
        )
    except NpyFormatError as exc:
        findings.append(
            _fail_finding("CHAIN_TAMPER", f"invalid embeddings.npy: {exc}")
        )
        npy_rows, npy_dim, raw_rows = -1, -1, []

    if npy_rows != row_count or npy_dim != vector_dim:
        findings.append(
            _fail_finding(
                "VECTOR_DIM_MISMATCH",
                f"embeddings.npy shape ({npy_rows}, {npy_dim}) != "
                f"manifest ({row_count}, {vector_dim})",
            )
        )

    # 4. Parse and cross-verify aligned_rows.jsonl.
    jsonl_lines = (
        (snap / "aligned_rows.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    if len(jsonl_lines) != row_count:
        findings.append(
            _fail_finding(
                "ORPHAN_METADATA",
                f"aligned_rows.jsonl has {len(jsonl_lines)} rows, "
                f"expected {row_count}",
            )
        )

    for idx, line in enumerate(jsonl_lines):
        try:
            rec = strict_json_loads(line)
            if not isinstance(rec, dict):
                raise CanonicalJSONError("row must be object")
        except CanonicalJSONError as exc:
            findings.append(
                _fail_finding(
                    "CHAIN_TAMPER", f"corrupt JSONL line {idx}: {exc}"
                )
            )
            continue
        if rec.get("row_index") != idx:
            findings.append(
                _fail_finding(
                    "CHAIN_TAMPER", f"non-contiguous row_index at line {idx}"
                )
            )
        meta_obj = rec.get("metadata")
        if (
            not isinstance(meta_obj, dict)
            or canonical_json_sha256(meta_obj) != rec.get("metadata_sha256")
        ):
            findings.append(
                _fail_finding(
                    "CHAIN_TAMPER", f"metadata_sha256 mismatch at row {idx}"
                )
            )
        if idx < len(raw_rows):
            row_bytes = raw_rows[idx]
            if sha256_bytes(row_bytes) != rec.get("vector_sha256"):
                findings.append(
                    _fail_finding(
                        "CHAIN_TAMPER",
                        f"vector_sha256 mismatch at row {idx}",
                    )
                )
            vec = unpack_f32_vector(row_bytes)
            if any(not math.isfinite(x) for x in vec):
                findings.append(
                    _fail_finding(
                        "VECTOR_NAN_INF", f"non-finite vector at row {idx}"
                    )
                )
            else:
                norm = l2_norm(vec)
                if norm <= norm_eps:
                    findings.append(
                        _fail_finding(
                            "VECTOR_ZERO_NORM",
                            f"zero-norm vector at row {idx}",
                        )
                    )
                elif norm_mode == "l2" and abs(norm - 1.0) > norm_tol:
                    findings.append(
                        _fail_finding(
                            "VECTOR_NORM_DRIFT",
                            f"l2 norm drift at row {idx}: {norm:.8f}",
                        )
                    )

    passed = len(findings) == 0
    return SnapshotVerificationResult(
        passed=passed,
        status=STATUS_PASS if passed else STATUS_FAIL,
        snapshot_sha256=str(manifest["snapshot_sha256"]),
        row_count=row_count,
        embedder_fingerprint_id=str(manifest["embedder_fingerprint_id"]),
        findings=tuple(findings),
    )


def load_snapshot_rows(
    snapshot_dir: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[float, ...]]]:
    """Load verified snapshot manifest, aligned rows, and unpacked vectors.

    Args:
        snapshot_dir: Path to a verified snapshot directory.

    Returns:
        Tuple of ``(manifest_dict, aligned_rows, unpacked_f32_vectors)``.

    Raises:
        CanonicalJSONError: If ``manifest.json`` or ``aligned_rows.jsonl`` is
            invalid strict JSON.
        NpyFormatError: If ``embeddings.npy`` is malformed.
        OSError: If reading snapshot files fails.
    """
    snap = Path(snapshot_dir)
    manifest = strict_json_loads((snap / "manifest.json").read_bytes())
    rows = [
        strict_json_loads(line)
        for line in (snap / "aligned_rows.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    _shape, raw_rows = read_npy_f32_rows(snap / "embeddings.npy")
    vecs = [unpack_f32_vector(rb) for rb in raw_rows]
    return manifest, rows, vecs


def export_snapshot(
    ledger_path: str | Path,
    out_root: str | Path,
    *,
    fingerprint: str | None = None,
    snapshot_name: str | None = None,
    check_workspace_dir: str | Path | None = None,
    check_metadata_schema: bool = True,
) -> SnapshotExportResult:
    """Perform monotonic Commit-or-Keep atomic snapshot export.

    Never mutates or replaces ``current`` unless full preflight verification,
    staging write, fsync, and independent post-write verification all pass.

    Args:
        ledger_path: Path to the SQLite embedding ledger.
        out_root: Output root directory where ``snapshots/``, ``current``, and
            ``previous`` are managed.
        fingerprint: Optional embedder fingerprint ID to isolate. Required when
            the ledger contains more than one embedder space.
        snapshot_name: Optional immutable directory name under ``snapshots/``.
            Defaults to ``snap-<snapshot_sha256[:16]>``.
        check_workspace_dir: Optional workspace root to audit on disk before
            exporting.
        check_metadata_schema: If ``True``, enforce metadata schema consistency
            during preflight verification.

    Returns:
        ``SnapshotExportResult`` describing the committed snapshot.

    Raises:
        SnapshotError: If preflight verification fails, the ledger or slice is
            empty, embedder spaces are mixed without selection,
            ``snapshot_name`` is unsafe or conflicts, or staging
            self-verification fails.
    """
    if check_workspace_dir is not None:
        report = audit_workspace(
            ledger_path,
            check_workspace_dir,
            expected_fingerprint=None,
            filter_fingerprint=fingerprint,
            allow_mixed_fingerprints=(fingerprint is not None),
            check_metadata_schema=check_metadata_schema,
        )
    else:
        report = verify_ledger(
            ledger_path,
            expected_fingerprint=None,
            filter_fingerprint=fingerprint,
            allow_mixed_fingerprints=(fingerprint is not None),
            check_metadata_schema=check_metadata_schema,
        )

    if not report.passed:
        codes_str = ",".join(report.codes)
        raise SnapshotError(
            report.codes[0] if report.codes else "SNAPSHOT_PREFLIGHT_FAILED",
            "refusing snapshot export: ledger verification "
            f"status={report.status} ({codes_str})",
        )

    if report.receipt_count == 0:
        raise SnapshotError(
            "EMPTY_LEDGER",
            "refusing snapshot export: ledger contains zero receipts",
        )

    if fingerprint is None:
        if len(report.embedder_fingerprints) != 1:
            raise SnapshotError(
                "EMBEDDER_FINGERPRINT_MISMATCH",
                "expected exactly 1 embedder fingerprint, "
                f"found {len(report.embedder_fingerprints)}",
            )
        active_fp = report.embedder_fingerprints[0]
    else:
        active_fp = fingerprint

    with open_connection(ledger_path, readonly=True) as conn:
        emb_row = conn.execute(
            "SELECT * FROM embedders WHERE fingerprint_id = ?;",
            (active_fp,),
        ).fetchone()
        if emb_row is None:
            raise SnapshotError(
                "EMBEDDER_FINGERPRINT_MISMATCH",
                f"embedder fingerprint {active_fp!r} not found in ledger",
            )
        emb_dict = strict_json_loads(str(emb_row["canonical_json"]))
        dim = int(emb_row["dim"])

        rows = conn.execute(
            """
            SELECT r.seq, r.receipt_id, r.entry_hash, r.blob_sha256,
                   r.structural_fingerprint, r.metadata_sha256,
                   r.vector_sha256, r.vector_blob, r.source_path,
                   m.canonical_json AS meta_json
            FROM receipts r
            JOIN metadata_records m
              ON m.metadata_sha256 = r.metadata_sha256
            WHERE r.embedder_fingerprint_id = ?
            ORDER BY r.seq ASC;
            """,
            (active_fp,),
        ).fetchall()

    if not rows:
        raise SnapshotError(
            "EMPTY_FINGERPRINT_SLICE",
            f"no receipts found for embedder fingerprint {active_fp!r}",
        )

    out_base = Path(out_root)
    snapshots_parent = out_base / "snapshots"
    snapshots_parent.mkdir(parents=True, exist_ok=True)

    staging_dir = out_base / f".staging-{os.getpid()}-{secrets.token_hex(6)}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        # 1. Write embeddings.npy (pure stdlib v1.0 <f4).
        vec_blobs = [bytes(r["vector_blob"]) for r in rows]
        npy_path = staging_dir / "embeddings.npy"
        npy_bytes_len = write_npy_v1_f32(npy_path, vec_blobs, dim)
        npy_sha, _ = sha256_file(npy_path)

        # 2. Write aligned_rows.jsonl (strict canonical JSON per line).
        jsonl_path = staging_dir / "aligned_rows.jsonl"
        lines: list[bytes] = []
        for idx, r in enumerate(rows):
            row_obj = {
                "blob_sha256": str(r["blob_sha256"]),
                "metadata": strict_json_loads(str(r["meta_json"])),
                "metadata_sha256": str(r["metadata_sha256"]),
                "receipt_id": str(r["receipt_id"]),
                "row_index": idx,
                "seq": int(r["seq"]),
                "source_path": str(r["source_path"]),
                "structural_fingerprint": str(r["structural_fingerprint"]),
                "vector_sha256": str(r["vector_sha256"]),
            }
            lines.append(canonical_json_bytes(row_obj) + b"\n")
        jsonl_payload = b"".join(lines)
        jsonl_path.write_bytes(jsonl_payload)
        jsonl_sha = sha256_bytes(jsonl_payload)
        jsonl_bytes_len = len(jsonl_payload)

        # 3. Write deterministic manifest.json (zero wall-clock variance).
        tip_seq = int(rows[-1]["seq"])
        tip_hash = str(rows[-1]["entry_hash"])
        manifest_core: dict[str, Any] = {
            "embedder": emb_dict,
            "embedder_fingerprint_id": active_fp,
            "files": {
                "aligned_rows.jsonl": {
                    "bytes": jsonl_bytes_len,
                    "sha256": jsonl_sha,
                },
                "embeddings.npy": {
                    "bytes": npy_bytes_len,
                    "sha256": npy_sha,
                },
            },
            "format_version": SNAPSHOT_FORMAT_VERSION,
            "ledger_tip_hash": tip_hash,
            "ledger_tip_seq": tip_seq,
            "row_count": len(rows),
            "vector_dim": dim,
            "vector_dtype": "<f4",
        }
        snap_sha = _compute_snapshot_sha256(manifest_core)
        manifest = dict(manifest_core)
        manifest["snapshot_sha256"] = snap_sha

        manifest_bytes = canonical_json_bytes(manifest) + b"\n"
        manifest_path = staging_dir / "manifest.json"
        manifest_path.write_bytes(manifest_bytes)
        manifest_sha = sha256_bytes(manifest_bytes)

        # 4. Write SHA256SUMS.txt.
        sums_lines = [
            f"{jsonl_sha}  aligned_rows.jsonl\n",
            f"{npy_sha}  embeddings.npy\n",
            f"{manifest_sha}  manifest.json\n",
        ]
        sums_path = staging_dir / "SHA256SUMS.txt"
        sums_path.write_text("".join(sums_lines), encoding="utf-8")

        # 5. Fsync all staged files and staging directory.
        for fname in REQUIRED_SNAPSHOT_FILES:
            _fsync_file(staging_dir / fname)
        _fsync_dir(staging_dir)

        # 6. Independently verify staging directory BEFORE promoting.
        ver = verify_snapshot(staging_dir)
        if not ver.passed:
            raise SnapshotError(
                "SNAPSHOT_VERIFICATION_FAILED",
                "staged snapshot failed self-verification: "
                f"{', '.join(ver.codes)}",
            )

        # 7. Move staging dir into immutable snapshots/<name>.
        final_name = (
            snapshot_name if snapshot_name else f"snap-{snap_sha[:16]}"
        )
        if (
            "/" in final_name
            or "\\" in final_name
            or final_name in (".", "..")
        ):
            raise SnapshotError(
                "INVALID_SNAPSHOT_NAME",
                f"unsafe snapshot name: {final_name!r}",
            )
        final_dir = snapshots_parent / final_name

        if final_dir.exists():
            existing_ver = verify_snapshot(final_dir)
            if (
                existing_ver.passed
                and existing_ver.snapshot_sha256 == snap_sha
            ):
                # Identical content already committed; discard duplicate stage.
                shutil.rmtree(staging_dir)
            else:
                raise SnapshotError(
                    "SNAPSHOT_NAME_CONFLICT",
                    "refusing to overwrite existing snapshot directory "
                    f"{final_dir}",
                )
        else:
            os.replace(staging_dir, final_dir)
            _fsync_dir(snapshots_parent)

        # 8. Atomically promote `current` symlink (preserving `previous`).
        current_link = out_base / "current"
        previous_link = out_base / "previous"
        new_rel_target = f"snapshots/{final_name}"
        if current_link.is_symlink():
            old_target = os.readlink(current_link)
            if old_target != new_rel_target:
                _atomic_symlink_replace(previous_link, old_target)
        _atomic_symlink_replace(current_link, new_rel_target)

        return SnapshotExportResult(
            snapshot_dir=str(final_dir),
            current_link=str(current_link),
            snapshot_sha256=snap_sha,
            embedder_fingerprint_id=active_fp,
            row_count=len(rows),
            vector_dim=dim,
            manifest=manifest,
        )
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def rollback_snapshot(
    out_root: str | Path,
    *,
    target_snapshot: str | None = None,
) -> dict[str, Any]:
    """Atomically roll back ``current`` to ``previous`` or a named snapshot.

    Verifies the target snapshot directory before updating ``current`` and
    swaps the displaced target into ``previous``.

    Args:
        out_root: Snapshot root directory containing ``current`` and
            ``previous`` symlinks.
        target_snapshot: Optional snapshot directory name under ``snapshots/``.
            Defaults to the target of the ``previous`` symlink.

    Returns:
        Dictionary containing ``current_link``, ``rolled_back_to``,
        ``snapshot_sha256``, and ``row_count``.

    Raises:
        SnapshotError: If ``target_snapshot`` is unsafe, ``previous`` does not
            exist, or the target snapshot fails ``verify_snapshot``.
    """
    out_base = Path(out_root)
    current_link = out_base / "current"
    previous_link = out_base / "previous"

    if target_snapshot is not None:
        if (
            "/" in target_snapshot
            or "\\" in target_snapshot
            or target_snapshot in (".", "..")
        ):
            raise SnapshotError(
                "INVALID_SNAPSHOT_NAME",
                f"unsafe snapshot name: {target_snapshot!r}",
            )
        rel_target = f"snapshots/{target_snapshot}"
        target_dir = out_base / rel_target
    else:
        if not previous_link.is_symlink():
            raise SnapshotError(
                "NO_PREVIOUS_SNAPSHOT",
                "no previous snapshot pointer available",
            )
        rel_target = os.readlink(previous_link)
        target_dir = out_base / rel_target

    ver = verify_snapshot(target_dir)
    if not ver.passed:
        raise SnapshotError(
            "SNAPSHOT_VERIFICATION_FAILED",
            f"refusing rollback to unverified snapshot {target_dir}: "
            f"{', '.join(ver.codes)}",
        )

    old_target = (
        os.readlink(current_link) if current_link.is_symlink() else None
    )
    _atomic_symlink_replace(current_link, rel_target)
    if old_target is not None and old_target != rel_target:
        _atomic_symlink_replace(previous_link, old_target)

    return {
        "current_link": str(current_link),
        "rolled_back_to": str(target_dir),
        "snapshot_sha256": ver.snapshot_sha256,
        "row_count": ver.row_count,
    }
