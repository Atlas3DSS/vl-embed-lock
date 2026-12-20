"""Atomic content-addressed ledger, drift bisector, and snapshot lock.

Exports the public Python API for canonical hashing, strict RFC-8259 JSON,
append-only SQLite WAL ledgers, fail-closed integrity and workspace audits,
pure-stdlib NumPy `.npy` v1.0 serialization, monotonic snapshot export and
rollback, and single-space prefiltered cosine search.
"""

from .audit import (
    AuditFinding,
    AuditReport,
    audit_workspace,
    diff_snapshots,
    verify_ledger,
)
from .canonical import (
    ALLOWED_MODALITIES,
    CanonicalJSONError,
    canonical_json_bytes,
    canonical_json_dumps,
    canonical_json_sha256,
    extract_metadata_schema,
    extract_structural_info,
    fingerprint_blob_bytes,
    fingerprint_blob_file,
    parse_image_header,
    sha256_bytes,
    sha256_file,
    strict_json_loads,
)
from .ledger import (
    AnchorPair,
    BlobConflictError,
    CASConflictError,
    EmbedderFingerprint,
    EmbedderNotFoundError,
    EmbedLedger,
    LedgerError,
    Receipt,
    VectorValidationError,
)
from .npy_io import (
    NpyFormatError,
    cosine_similarity,
    encode_npy_v1_f32_bytes,
    l2_norm,
    pack_f32_vector,
    parse_npy_bytes,
    read_npy_f32_rows,
    unpack_f32_vector,
    write_npy_v1_f32,
)
from .query import QueryAlignmentError, QueryHit, QueryResult, query_ledger
from .snapshot import (
    SnapshotError,
    SnapshotExportResult,
    SnapshotVerificationResult,
    export_snapshot,
    rollback_snapshot,
    verify_snapshot,
)

__version__ = "0.1.0"

__all__ = [
    "ALLOWED_MODALITIES",
    "AnchorPair",
    "AuditFinding",
    "AuditReport",
    "BlobConflictError",
    "CASConflictError",
    "CanonicalJSONError",
    "EmbedLedger",
    "EmbedderFingerprint",
    "EmbedderNotFoundError",
    "LedgerError",
    "NpyFormatError",
    "QueryAlignmentError",
    "QueryHit",
    "QueryResult",
    "Receipt",
    "SnapshotError",
    "SnapshotExportResult",
    "SnapshotVerificationResult",
    "VectorValidationError",
    "__version__",
    "audit_workspace",
    "canonical_json_bytes",
    "canonical_json_dumps",
    "canonical_json_sha256",
    "cosine_similarity",
    "diff_snapshots",
    "encode_npy_v1_f32_bytes",
    "export_snapshot",
    "extract_metadata_schema",
    "extract_structural_info",
    "fingerprint_blob_bytes",
    "fingerprint_blob_file",
    "l2_norm",
    "pack_f32_vector",
    "parse_image_header",
    "parse_npy_bytes",
    "query_ledger",
    "read_npy_f32_rows",
    "rollback_snapshot",
    "sha256_bytes",
    "sha256_file",
    "strict_json_loads",
    "unpack_f32_vector",
    "verify_ledger",
    "verify_snapshot",
    "write_npy_v1_f32",
]
