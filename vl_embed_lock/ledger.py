"""Atomic SQLite WAL append-only content-addressed embedding ledger.

Manages immutable registration of embedder fingerprints, blobs, canonical
metadata records, hash-chained receipts, and alignment anchor triplets backed
by SQLite WAL mode, ``PRAGMA foreign_keys=ON``, and ``BEFORE UPDATE`` /
``BEFORE DELETE`` abort triggers on every table.
"""

from __future__ import annotations

import contextlib
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from .canonical import (
    ALLOWED_MODALITIES,
    CanonicalJSONError,
    canonical_json_dumps,
    canonical_json_sha256,
    extract_metadata_schema,
    fingerprint_blob_bytes,
    sha256_bytes,
    strict_json_loads,
)
from .npy_io import l2_norm, pack_f32_vector

SCHEMA_VERSION = 1
GENESIS_HASH = "0" * 64
DEFAULT_NORM_EPS = 1e-12
DEFAULT_L2_TOL = 1e-4
ALLOWED_NORM_MODES: tuple[str, ...] = ("l2", "raw")

_IMMUTABLE_TABLES: tuple[str, ...] = (
    "ledger_meta",
    "embedders",
    "blobs",
    "metadata_records",
    "receipts",
    "anchor_pairs",
)

REQUIRED_TRIGGERS: tuple[str, ...] = tuple(
    name
    for table in _IMMUTABLE_TABLES
    for name in (f"trg_{table}_no_update", f"trg_{table}_no_delete")
)


class LedgerError(Exception):
    """Base error for ledger integrity, alignment, or contract violations.

    Attributes:
        code: Machine-readable violation code (e.g. ``"CHAIN_TAMPER"``).
        message: Human-readable explanation of the failure.
    """

    def __init__(self, code: str, message: str) -> None:
        """Initialize a ledger error with a violation code and message.

        Args:
            code: Machine-readable violation identifier.
            message: Human-readable diagnostic message.
        """
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class CASConflictError(LedgerError):
    """Raised when expected CAS sequence does not match current ledger tip.

    Attributes:
        expected_seq: Sequence number supplied by the caller.
        actual_seq: Current latest receipt sequence stored in the ledger.
    """

    def __init__(self, expected_seq: int, actual_seq: int) -> None:
        """Initialize a compare-and-swap conflict error.

        Args:
            expected_seq: Caller-expected ledger tip sequence number.
            actual_seq: Actual tip sequence number observed inside transaction.
        """
        super().__init__(
            "CAS_CONFLICT",
            f"expected ledger seq {expected_seq}, "
            f"but current tip seq is {actual_seq}",
        )
        self.expected_seq = expected_seq
        self.actual_seq = actual_seq


class VectorValidationError(LedgerError):
    """Raised when a vector fails dim, finiteness, norm, or hash checks."""


class EmbedderNotFoundError(LedgerError):
    """Raised when referencing an unregistered embedder fingerprint."""


class BlobConflictError(LedgerError):
    """Raised when a blob hash is re-ingested with conflicting modality."""


@dataclass(frozen=True)
class EmbedderFingerprint:
    """Immutable specification of an embedding model and vector contract.

    Attributes:
        model_id: Model identifier string (e.g. ``"clip-vit-b32"``).
        model_revision: Pinned revision tag, checkpoint hash, or commit SHA.
        preprocess_sha256: SHA-256 digest of preprocessing code or config.
        dtype: Declared encoder output dtype (e.g. ``"float32"``).
        dim: Positive integer vector dimensionality.
        norm_mode: Normalization contract: ``"l2"`` or ``"raw"``.
        device_arch: Execution architecture tag (e.g. ``"cpu"``).
    """

    model_id: str
    model_revision: str
    preprocess_sha256: str
    dtype: str
    dim: int
    norm_mode: str
    device_arch: str

    def __post_init__(self) -> None:
        """Validate all embedder fingerprint fields on instantiation.

        Raises:
            ValueError: If any string field is empty, ``dim`` is not a
                positive integer, or ``norm_mode`` is unsupported.
        """
        string_fields = (
            "model_id",
            "model_revision",
            "preprocess_sha256",
            "dtype",
            "device_arch",
        )
        for field_name in string_fields:
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if (
            isinstance(self.dim, bool)
            or not isinstance(self.dim, int)
            or self.dim <= 0
        ):
            raise ValueError(
                f"dim must be a positive integer, got {self.dim!r}"
            )
        if self.norm_mode not in ALLOWED_NORM_MODES:
            raise ValueError(
                f"norm_mode must be one of {ALLOWED_NORM_MODES}, "
                f"got {self.norm_mode!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return canonical dictionary representation excluding derived ID.

        Returns:
            Dictionary of the seven immutable embedder specification fields.
        """
        return {
            "device_arch": self.device_arch,
            "dim": self.dim,
            "dtype": self.dtype,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "norm_mode": self.norm_mode,
            "preprocess_sha256": self.preprocess_sha256,
        }

    @property
    def fingerprint_id(self) -> str:
        """Return deterministic SHA-256 digest of the canonical embedder dict.

        Returns:
            64-character lowercase hex embedder fingerprint identifier.
        """
        return canonical_json_sha256(self.to_dict())

    def to_record_dict(self) -> dict[str, Any]:
        """Return canonical embedder dictionary including ``fingerprint_id``.

        Returns:
            Dictionary of specification fields plus ``fingerprint_id``.
        """
        out = self.to_dict()
        out["fingerprint_id"] = self.fingerprint_id
        return out


@dataclass(frozen=True)
class Receipt:
    """Sealed receipt binding blob, structure, metadata, embedder, and vector.

    Attributes:
        seq: 1-based monotonic sequence number in the ledger hash chain.
        receipt_id: Immutable receipt identifier (equals ``entry_hash``).
        prev_hash: ``entry_hash`` of the prior receipt, or ``GENESIS_HASH``.
        entry_hash: Canonical SHA-256 digest over all receipt bindings.
        blob_sha256: SHA-256 digest of raw input blob bytes.
        structural_fingerprint: SHA-256 of canonical structural header JSON.
        metadata_sha256: SHA-256 digest of canonical metadata JSON bytes.
        embedder_fingerprint_id: Registered embedder space identifier.
        vector_sha256: SHA-256 digest of packed little-endian ``<f4`` vector.
        vector_dim: Number of float32 components in the vector.
        vector_l2_norm: L2 norm computed over unpacked float32 values.
        source_path: Logical relative path used during workspace audits.
        created_at_utc: UTC ISO-8601 ingestion timestamp.
    """

    seq: int
    receipt_id: str
    prev_hash: str
    entry_hash: str
    blob_sha256: str
    structural_fingerprint: str
    metadata_sha256: str
    embedder_fingerprint_id: str
    vector_sha256: str
    vector_dim: int
    vector_l2_norm: float
    source_path: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize receipt fields to a JSON-ready dictionary.

        Returns:
            Dictionary containing all receipt fields.
        """
        return {
            "blob_sha256": self.blob_sha256,
            "created_at_utc": self.created_at_utc,
            "embedder_fingerprint_id": self.embedder_fingerprint_id,
            "entry_hash": self.entry_hash,
            "metadata_sha256": self.metadata_sha256,
            "prev_hash": self.prev_hash,
            "receipt_id": self.receipt_id,
            "seq": self.seq,
            "source_path": self.source_path,
            "structural_fingerprint": self.structural_fingerprint,
            "vector_dim": self.vector_dim,
            "vector_l2_norm": self.vector_l2_norm,
            "vector_sha256": self.vector_sha256,
        }


@dataclass(frozen=True)
class AnchorPair:
    """Deterministic alignment anchor triplet for margin checks.

    Audits enforce ``cos(pos_blob_a, pos_blob_b) - cos(pos_blob_a, neg_blob_c)
    >= min_margin`` within each verified embedder space.

    Attributes:
        anchor_id: Deterministic SHA-256 identifier of the anchor spec.
        pos_blob_a: SHA-256 of anchor reference blob A.
        pos_blob_b: SHA-256 of positive pair blob B.
        neg_blob_c: SHA-256 of negative contrast blob C.
        min_margin: Minimum allowed cosine margin ``sim(a, b) - sim(a, c)``.
        label: Optional human-readable description for diagnostics.
        created_at_utc: UTC ISO-8601 registration timestamp.
    """

    anchor_id: str
    pos_blob_a: str
    pos_blob_b: str
    neg_blob_c: str
    min_margin: float
    label: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize anchor triplet fields to a JSON-ready dictionary.

        Returns:
            Dictionary containing all anchor specification fields.
        """
        return {
            "anchor_id": self.anchor_id,
            "created_at_utc": self.created_at_utc,
            "label": self.label,
            "min_margin": self.min_margin,
            "neg_blob_c": self.neg_blob_c,
            "pos_blob_a": self.pos_blob_a,
            "pos_blob_b": self.pos_blob_b,
        }


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ``YYYY-MM-DDTHH:MM:SSZ``.

    Returns:
        ISO-8601 UTC timestamp string.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_receipt_hash(
    *,
    seq: int,
    prev_hash: str,
    blob_sha256: str,
    structural_fingerprint: str,
    metadata_sha256: str,
    embedder_fingerprint_id: str,
    vector_sha256: str,
    vector_dim: int,
    source_path: str,
) -> str:
    """Deterministically hash canonical receipt bindings into ``entry_hash``.

    Args:
        seq: Monotonic 1-based receipt sequence number.
        prev_hash: Hash of the previous receipt or ``GENESIS_HASH``.
        blob_sha256: SHA-256 digest of blob bytes.
        structural_fingerprint: Structural header fingerprint SHA-256.
        metadata_sha256: Canonical metadata JSON SHA-256.
        embedder_fingerprint_id: Registered embedder fingerprint ID.
        vector_sha256: SHA-256 digest of packed ``<f4`` vector bytes.
        vector_dim: Vector dimension.
        source_path: Logical relative source path.

    Returns:
        64-character lowercase hex SHA-256 digest used as ``entry_hash`` and
        ``receipt_id``.
    """
    payload = {
        "blob_sha256": blob_sha256,
        "embedder_fingerprint_id": embedder_fingerprint_id,
        "metadata_sha256": metadata_sha256,
        "prev_hash": prev_hash,
        "seq": seq,
        "source_path": source_path,
        "structural_fingerprint": structural_fingerprint,
        "vector_dim": vector_dim,
        "vector_sha256": vector_sha256,
    }
    return canonical_json_sha256(payload)


def compute_anchor_id(
    *,
    pos_blob_a: str,
    pos_blob_b: str,
    neg_blob_c: str,
    min_margin: float,
    label: str,
) -> str:
    """Deterministically hash an alignment anchor triplet specification.

    Args:
        pos_blob_a: SHA-256 digest of reference blob A.
        pos_blob_b: SHA-256 digest of positive blob B.
        neg_blob_c: SHA-256 digest of negative blob C.
        min_margin: Minimum required cosine margin.
        label: Optional descriptive anchor label.

    Returns:
        64-character lowercase hex SHA-256 digest identifying the anchor.
    """
    payload = {
        "label": label,
        "min_margin": min_margin,
        "neg_blob_c": neg_blob_c,
        "pos_blob_a": pos_blob_a,
        "pos_blob_b": pos_blob_b,
    }
    return canonical_json_sha256(payload)


@contextlib.contextmanager
def open_connection(
    path: str | Path, *, readonly: bool = False
) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with ``foreign_keys=ON`` and guaranteed close.

    Writable connections also enable ``journal_mode=WAL`` and
    ``synchronous=FULL``.

    Args:
        path: Filesystem path to the SQLite ledger database.
        readonly: If ``True``, open using SQLite ``?mode=ro`` URI mode.

    Yields:
        Configured ``sqlite3.Connection`` with ``sqlite3.Row`` row factory.
    """
    db_path = Path(path)
    if readonly:
        uri = f"file:{db_path.resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, isolation_level=None)
    else:
        conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        if not readonly:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=FULL;")
        yield conn
    finally:
        conn.close()


def _create_schema(conn: sqlite3.Connection) -> None:
    """Create all append-only ledger tables, indexes, triggers, and metadata.

    Args:
        conn: Open writable SQLite connection inside an active transaction.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ledger_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS embedders (
            fingerprint_id TEXT PRIMARY KEY,
            model_id TEXT NOT NULL,
            model_revision TEXT NOT NULL,
            preprocess_sha256 TEXT NOT NULL,
            dtype TEXT NOT NULL,
            dim INTEGER NOT NULL CHECK(dim > 0),
            norm_mode TEXT NOT NULL CHECK(norm_mode IN ('l2', 'raw')),
            device_arch TEXT NOT NULL,
            canonical_json TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS blobs (
            blob_sha256 TEXT PRIMARY KEY,
            modality TEXT NOT NULL
                CHECK(modality IN (
                    'image', 'mesh', 'audio', 'text', 'binary'
                )),
            byte_size INTEGER NOT NULL CHECK(byte_size >= 0),
            structural_fingerprint TEXT NOT NULL,
            structural_info_json TEXT NOT NULL,
            source_uri TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS metadata_records (
            metadata_sha256 TEXT PRIMARY KEY,
            canonical_json TEXT NOT NULL,
            schema_json TEXT NOT NULL,
            schema_fingerprint TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS receipts (
            seq INTEGER PRIMARY KEY,
            receipt_id TEXT NOT NULL UNIQUE,
            prev_hash TEXT NOT NULL,
            entry_hash TEXT NOT NULL UNIQUE,
            blob_sha256 TEXT NOT NULL REFERENCES blobs(blob_sha256),
            structural_fingerprint TEXT NOT NULL,
            metadata_sha256 TEXT NOT NULL
                REFERENCES metadata_records(metadata_sha256),
            embedder_fingerprint_id TEXT NOT NULL
                REFERENCES embedders(fingerprint_id),
            vector_sha256 TEXT NOT NULL,
            vector_dim INTEGER NOT NULL CHECK(vector_dim > 0),
            vector_l2_norm REAL NOT NULL,
            vector_blob BLOB NOT NULL,
            source_path TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS anchor_pairs (
            anchor_id TEXT PRIMARY KEY,
            pos_blob_a TEXT NOT NULL REFERENCES blobs(blob_sha256),
            pos_blob_b TEXT NOT NULL REFERENCES blobs(blob_sha256),
            neg_blob_c TEXT NOT NULL REFERENCES blobs(blob_sha256),
            min_margin REAL NOT NULL,
            label TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_receipts_embedder "
        "ON receipts(embedder_fingerprint_id, seq);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_receipts_blob "
        "ON receipts(blob_sha256);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_receipts_metadata "
        "ON receipts(metadata_sha256);"
    )

    # Immutability triggers on every append-only table.
    for table in _IMMUTABLE_TABLES:
        upd_msg = f"immutable ledger: UPDATE forbidden on {table}"
        conn.execute(
            f"""
            CREATE TRIGGER IF NOT EXISTS trg_{table}_no_update
            BEFORE UPDATE ON {table}
            BEGIN
                SELECT RAISE(ABORT, '{upd_msg}');
            END;
            """
        )
        del_msg = f"immutable ledger: DELETE forbidden on {table}"
        conn.execute(
            f"""
            CREATE TRIGGER IF NOT EXISTS trg_{table}_no_delete
            BEFORE DELETE ON {table}
            BEGIN
                SELECT RAISE(ABORT, '{del_msg}');
            END;
            """
        )

    now = _utc_now_iso()
    conn.execute(
        "INSERT OR IGNORE INTO ledger_meta(key, value) "
        "VALUES ('schema_version', ?);",
        (str(SCHEMA_VERSION),),
    )
    conn.execute(
        "INSERT OR IGNORE INTO ledger_meta(key, value) "
        "VALUES ('genesis_hash', ?);",
        (GENESIS_HASH,),
    )
    conn.execute(
        "INSERT OR IGNORE INTO ledger_meta(key, value) "
        "VALUES ('created_at_utc', ?);",
        (now,),
    )


def _normalize_vector_input(vector: Any) -> list[float]:
    """Convert Python sequences or optional 1D NumPy arrays to a flat list.

    Args:
        vector: 1D numeric sequence or array supporting ``.tolist()``.

    Returns:
        Flat Python list of candidate vector elements.

    Raises:
        VectorValidationError: If ``vector`` is not a flat 1D sequence.
    """
    if hasattr(vector, "tolist") and not isinstance(
        vector, (list, tuple, bytes, bytearray)
    ):
        vector = vector.tolist()
    if isinstance(vector, (str, bytes, bytearray)) or not isinstance(
        vector, Sequence
    ):
        raise VectorValidationError(
            "VECTOR_DIM_MISMATCH",
            f"vector must be a 1D numeric sequence, "
            f"got {type(vector).__name__}",
        )
    out = list(vector)
    if out and isinstance(out[0], (list, tuple)):
        raise VectorValidationError(
            "VECTOR_DIM_MISMATCH", "vector must be 1D, not nested"
        )
    return out


def validate_and_pack_vector(
    vector: Any,
    *,
    expected_dim: int,
    norm_mode: str,
    norm_eps: float = DEFAULT_NORM_EPS,
    norm_tol: float = DEFAULT_L2_TOL,
    expected_vector_sha256: str | None = None,
) -> tuple[bytes, str, float]:
    """Validate vector invariants and pack into little-endian float32 bytes.

    Args:
        vector: 1D numeric sequence or optional ``numpy.ndarray``.
        expected_dim: Required vector dimensionality.
        norm_mode: Normalization contract (``"l2"`` or ``"raw"``).
        norm_eps: Minimum L2 norm threshold below which vectors fail as zero.
        norm_tol: Tolerance around ``1.0`` enforced when ``norm_mode == "l2"``.
        expected_vector_sha256: Optional SHA-256 guard for the packed bytes.

    Returns:
        Tuple of ``(f32_bytes, vector_sha256, l2_norm)``.

    Raises:
        VectorValidationError: If dimension, finiteness, float32 range, norm,
            or optional hash guard checks fail.
    """
    flat = _normalize_vector_input(vector)
    if len(flat) != expected_dim:
        raise VectorValidationError(
            "VECTOR_DIM_MISMATCH",
            f"expected vector dim {expected_dim}, got {len(flat)}",
        )

    for idx, val in enumerate(flat):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise VectorValidationError(
                "VECTOR_NAN_INF",
                f"vector element at index {idx} is non-numeric "
                f"({type(val).__name__})",
            )
        if not math.isfinite(float(val)):
            raise VectorValidationError(
                "VECTOR_NAN_INF",
                f"vector contains non-finite element at index {idx}: {val!r}",
            )

    try:
        vec_bytes, unpacked = pack_f32_vector(flat)
    except ValueError as exc:
        raise VectorValidationError("VECTOR_NAN_INF", str(exc)) from exc

    norm = l2_norm(unpacked)
    if not math.isfinite(norm):
        raise VectorValidationError(
            "VECTOR_NAN_INF", "vector L2 norm overflowed to non-finite"
        )
    if norm <= norm_eps:
        raise VectorValidationError(
            "VECTOR_ZERO_NORM",
            f"vector L2 norm {norm:.6e} <= eps {norm_eps:.6e}",
        )
    if norm_mode == "l2" and abs(norm - 1.0) > norm_tol:
        raise VectorValidationError(
            "VECTOR_NORM_DRIFT",
            f"l2 norm_mode requires |norm - 1.0| <= {norm_tol}, "
            f"got norm={norm:.8f}",
        )

    vec_sha = sha256_bytes(vec_bytes)
    if (
        expected_vector_sha256 is not None
        and vec_sha != expected_vector_sha256
    ):
        raise VectorValidationError(
            "VECTOR_HASH_MISMATCH",
            f"expected vector_sha256 {expected_vector_sha256}, got {vec_sha}",
        )
    return vec_bytes, vec_sha, norm


class EmbedLedger:
    """Handle to an atomic SQLite WAL append-only embedding ledger.

    Attributes:
        path: Filesystem ``Path`` to the SQLite ledger database file.
    """

    def __init__(self, path: str | Path) -> None:
        """Initialize a ledger handle for the given SQLite path.

        Args:
            path: Target SQLite database file path.
        """
        self.path = Path(path)

    def init(self) -> Path:
        """Create or verify the ledger schema and immutability triggers.

        Returns:
            ``Path`` to the initialized SQLite ledger file.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open_connection(self.path, readonly=False) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                _create_schema(conn)
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        return self.path

    def register_embedder(self, fingerprint: EmbedderFingerprint) -> str:
        """Idempotently register an immutable ``EmbedderFingerprint``.

        Args:
            fingerprint: Validated ``EmbedderFingerprint`` specification.

        Returns:
            64-character lowercase hex ``fingerprint_id``.

        Raises:
            LedgerError: With code ``"CHAIN_TAMPER"`` if an existing row shares
                the same ``fingerprint_id`` with differing canonical JSON.
        """
        fp_id = fingerprint.fingerprint_id
        canon = canonical_json_dumps(fingerprint.to_dict())
        now = _utc_now_iso()
        with open_connection(self.path, readonly=False) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT canonical_json FROM embedders "
                    "WHERE fingerprint_id = ?;",
                    (fp_id,),
                ).fetchone()
                if row is not None:
                    if row["canonical_json"] != canon:
                        raise LedgerError(
                            "CHAIN_TAMPER",
                            f"embedder fingerprint collision for {fp_id}",
                        )
                    conn.execute("COMMIT;")
                    return fp_id

                conn.execute(
                    """
                    INSERT INTO embedders(
                        fingerprint_id, model_id, model_revision,
                        preprocess_sha256, dtype, dim, norm_mode,
                        device_arch, canonical_json, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        fp_id,
                        fingerprint.model_id,
                        fingerprint.model_revision,
                        fingerprint.preprocess_sha256,
                        fingerprint.dtype,
                        fingerprint.dim,
                        fingerprint.norm_mode,
                        fingerprint.device_arch,
                        canon,
                        now,
                    ),
                )
                conn.execute("COMMIT;")
                return fp_id
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def get_embedder(self, fingerprint_id: str) -> EmbedderFingerprint | None:
        """Look up a registered embedder by its ``fingerprint_id``.

        Args:
            fingerprint_id: Embedder fingerprint SHA-256 identifier.

        Returns:
            Matching ``EmbedderFingerprint`` instance, or ``None`` if absent.
        """
        with open_connection(self.path, readonly=True) as conn:
            row = conn.execute(
                "SELECT * FROM embedders WHERE fingerprint_id = ?;",
                (fingerprint_id,),
            ).fetchone()
            if row is None:
                return None
            return EmbedderFingerprint(
                model_id=row["model_id"],
                model_revision=row["model_revision"],
                preprocess_sha256=row["preprocess_sha256"],
                dtype=row["dtype"],
                dim=int(row["dim"]),
                norm_mode=row["norm_mode"],
                device_arch=row["device_arch"],
            )

    def list_embedders(self) -> list[EmbedderFingerprint]:
        """Return all registered embedders ordered by ``fingerprint_id``.

        Returns:
            List of ``EmbedderFingerprint`` records in ascending ID order.
        """
        with open_connection(self.path, readonly=True) as conn:
            rows = conn.execute(
                "SELECT * FROM embedders ORDER BY fingerprint_id ASC;"
            ).fetchall()
            return [
                EmbedderFingerprint(
                    model_id=row["model_id"],
                    model_revision=row["model_revision"],
                    preprocess_sha256=row["preprocess_sha256"],
                    dtype=row["dtype"],
                    dim=int(row["dim"]),
                    norm_mode=row["norm_mode"],
                    device_arch=row["device_arch"],
                )
                for row in rows
            ]

    def tip(self) -> tuple[int, str]:
        """Return the current ledger chain tip ``(latest_seq, entry_hash)``.

        Returns:
            ``(latest_seq, latest_entry_hash)``, or ``(0, GENESIS_HASH)`` when
            the ledger has no receipts.
        """
        with open_connection(self.path, readonly=True) as conn:
            row = conn.execute(
                "SELECT seq, entry_hash FROM receipts "
                "ORDER BY seq DESC LIMIT 1;"
            ).fetchone()
            if row is None:
                return 0, GENESIS_HASH
            return int(row["seq"]), str(row["entry_hash"])

    def ingest(
        self,
        *,
        modality: str,
        metadata: dict[str, Any] | str | bytes,
        embedder_fingerprint_id: str,
        vector: Any,
        blob_bytes: bytes | None = None,
        blob_path: str | Path | None = None,
        source_path: str | None = None,
        expected_seq: int | None = None,
        expected_vector_sha256: str | None = None,
        norm_eps: float = DEFAULT_NORM_EPS,
        norm_tol: float = DEFAULT_L2_TOL,
    ) -> Receipt:
        """Atomically seal blob, structure, metadata, embedder, and vector.

        Args:
            modality: Modality tag in ``ALLOWED_MODALITIES``.
            metadata: Metadata dictionary or strict JSON ``str``/``bytes``.
            embedder_fingerprint_id: Registered embedder fingerprint ID.
            vector: 1D numeric sequence or optional ``numpy.ndarray``.
            blob_bytes: Raw blob bytes (mutually exclusive with ``blob_path``).
            blob_path: Path to blob file (mutually exclusive with
                ``blob_bytes``).
            source_path: Logical relative path stored for workspace audits.
                Defaults to ``Path(blob_path).name`` or ``""``.
            expected_seq: Optional CAS tip sequence guard.
            expected_vector_sha256: Optional exact SHA-256 guard over packed
                ``<f4`` vector bytes.
            norm_eps: Minimum non-zero L2 norm threshold.
            norm_tol: Unit-norm tolerance enforced when ``norm_mode == "l2"``.

        Returns:
            Newly committed ``Receipt`` record.

        Raises:
            ValueError: If blob input arguments or ``modality`` are invalid.
            CanonicalJSONError: If ``metadata`` violates strict JSON rules.
            EmbedderNotFoundError: If ``embedder_fingerprint_id`` is unknown.
            VectorValidationError: If ``vector`` violates any vector invariant.
            CASConflictError: If ``expected_seq`` mismatches the ledger tip.
            BlobConflictError: If ``blob_sha256`` was previously ingested with
                a different modality or structural fingerprint.
        """
        if (blob_bytes is None) == (blob_path is None):
            raise ValueError("provide exactly one of blob_bytes or blob_path")
        if modality not in ALLOWED_MODALITIES:
            raise ValueError(
                f"unsupported modality {modality!r}; "
                f"expected {ALLOWED_MODALITIES}"
            )

        if blob_path is not None:
            p = Path(blob_path)
            raw_blob = p.read_bytes()
            resolved_source_path = (
                source_path if source_path is not None else p.name
            )
        else:
            assert blob_bytes is not None
            raw_blob = bytes(blob_bytes)
            resolved_source_path = (
                source_path if source_path is not None else ""
            )

        if isinstance(metadata, (str, bytes)):
            parsed_meta = strict_json_loads(metadata)
        else:
            parsed_meta = metadata
        if not isinstance(parsed_meta, dict):
            raise CanonicalJSONError("metadata must be a JSON object")

        meta_canon = canonical_json_dumps(parsed_meta)
        meta_sha = sha256_bytes(meta_canon.encode("utf-8", errors="strict"))
        schema_map = extract_metadata_schema(parsed_meta)
        schema_canon = canonical_json_dumps(schema_map)
        schema_fp = sha256_bytes(schema_canon.encode("utf-8", errors="strict"))

        blob_sha, struct_fp, struct_info = fingerprint_blob_bytes(
            raw_blob, modality
        )
        struct_canon = canonical_json_dumps(struct_info)

        now = _utc_now_iso()
        with open_connection(self.path, readonly=False) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                emb_row = conn.execute(
                    "SELECT * FROM embedders WHERE fingerprint_id = ?;",
                    (embedder_fingerprint_id,),
                ).fetchone()
                if emb_row is None:
                    raise EmbedderNotFoundError(
                        "EMBEDDER_FINGERPRINT_MISMATCH",
                        f"embedder fingerprint {embedder_fingerprint_id!r} "
                        "is not registered",
                    )

                emb_dim = int(emb_row["dim"])
                emb_norm_mode = str(emb_row["norm_mode"])
                vec_bytes, vec_sha, vec_norm = validate_and_pack_vector(
                    vector,
                    expected_dim=emb_dim,
                    norm_mode=emb_norm_mode,
                    norm_eps=norm_eps,
                    norm_tol=norm_tol,
                    expected_vector_sha256=expected_vector_sha256,
                )

                tip_row = conn.execute(
                    "SELECT seq, entry_hash FROM receipts "
                    "ORDER BY seq DESC LIMIT 1;"
                ).fetchone()
                current_seq = 0 if tip_row is None else int(tip_row["seq"])
                prev_hash = (
                    GENESIS_HASH
                    if tip_row is None
                    else str(tip_row["entry_hash"])
                )
                if expected_seq is not None and expected_seq != current_seq:
                    raise CASConflictError(expected_seq, current_seq)

                existing_blob = conn.execute(
                    "SELECT modality, structural_fingerprint FROM blobs "
                    "WHERE blob_sha256 = ?;",
                    (blob_sha,),
                ).fetchone()
                if existing_blob is not None:
                    if (
                        existing_blob["modality"] != modality
                        or existing_blob["structural_fingerprint"] != struct_fp
                    ):
                        raise BlobConflictError(
                            "BLOB_CONFLICT",
                            f"blob {blob_sha} already registered with "
                            f"modality={existing_blob['modality']!r}, "
                            "structural_fingerprint="
                            f"{existing_blob['structural_fingerprint']!r}",
                        )
                else:
                    conn.execute(
                        """
                        INSERT INTO blobs(
                            blob_sha256, modality, byte_size,
                            structural_fingerprint, structural_info_json,
                            source_uri, created_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            blob_sha,
                            modality,
                            len(raw_blob),
                            struct_fp,
                            struct_canon,
                            resolved_source_path,
                            now,
                        ),
                    )

                existing_meta = conn.execute(
                    "SELECT canonical_json FROM metadata_records "
                    "WHERE metadata_sha256 = ?;",
                    (meta_sha,),
                ).fetchone()
                if existing_meta is None:
                    conn.execute(
                        """
                        INSERT INTO metadata_records(
                            metadata_sha256, canonical_json, schema_json,
                            schema_fingerprint, created_at_utc
                        ) VALUES (?, ?, ?, ?, ?);
                        """,
                        (meta_sha, meta_canon, schema_canon, schema_fp, now),
                    )

                next_seq = current_seq + 1
                entry_hash = compute_receipt_hash(
                    seq=next_seq,
                    prev_hash=prev_hash,
                    blob_sha256=blob_sha,
                    structural_fingerprint=struct_fp,
                    metadata_sha256=meta_sha,
                    embedder_fingerprint_id=embedder_fingerprint_id,
                    vector_sha256=vec_sha,
                    vector_dim=emb_dim,
                    source_path=resolved_source_path,
                )
                receipt_id = entry_hash

                conn.execute(
                    """
                    INSERT INTO receipts(
                        seq, receipt_id, prev_hash, entry_hash, blob_sha256,
                        structural_fingerprint, metadata_sha256,
                        embedder_fingerprint_id, vector_sha256, vector_dim,
                        vector_l2_norm, vector_blob, source_path,
                        created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        next_seq,
                        receipt_id,
                        prev_hash,
                        entry_hash,
                        blob_sha,
                        struct_fp,
                        meta_sha,
                        embedder_fingerprint_id,
                        vec_sha,
                        emb_dim,
                        vec_norm,
                        sqlite3.Binary(vec_bytes),
                        resolved_source_path,
                        now,
                    ),
                )
                conn.execute("COMMIT;")
                return Receipt(
                    seq=next_seq,
                    receipt_id=receipt_id,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                    blob_sha256=blob_sha,
                    structural_fingerprint=struct_fp,
                    metadata_sha256=meta_sha,
                    embedder_fingerprint_id=embedder_fingerprint_id,
                    vector_sha256=vec_sha,
                    vector_dim=emb_dim,
                    vector_l2_norm=vec_norm,
                    source_path=resolved_source_path,
                    created_at_utc=now,
                )
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def add_anchor_pair(
        self,
        pos_blob_a: str,
        pos_blob_b: str,
        neg_blob_c: str,
        *,
        min_margin: float = 0.2,
        label: str = "",
    ) -> AnchorPair:
        """Register an immutable alignment anchor triplet over ledger blobs.

        Args:
            pos_blob_a: SHA-256 of anchor reference blob A.
            pos_blob_b: SHA-256 of positive pair blob B.
            neg_blob_c: SHA-256 of negative contrast blob C.
            min_margin: Minimum required cosine margin ``sim(a,b) - sim(a,c)``.
            label: Optional human-readable anchor description.

        Returns:
            Committed or existing idempotent ``AnchorPair`` record.

        Raises:
            ValueError: If ``min_margin`` is not a finite float.
            LedgerError: With code ``"ORPHAN_VECTOR"`` if any referenced blob
                is not yet present in the ``blobs`` table.
        """
        if isinstance(min_margin, bool) or not isinstance(
            min_margin, (int, float)
        ):
            raise ValueError("min_margin must be a finite float")
        margin_f = float(min_margin)
        if not math.isfinite(margin_f):
            raise ValueError("min_margin must be finite")
        if margin_f == 0.0 and math.copysign(1.0, margin_f) < 0.0:
            margin_f = 0.0

        anchor_id = compute_anchor_id(
            pos_blob_a=pos_blob_a,
            pos_blob_b=pos_blob_b,
            neg_blob_c=neg_blob_c,
            min_margin=margin_f,
            label=label,
        )
        now = _utc_now_iso()
        with open_connection(self.path, readonly=False) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                for name, sha in (
                    ("pos_blob_a", pos_blob_a),
                    ("pos_blob_b", pos_blob_b),
                    ("neg_blob_c", neg_blob_c),
                ):
                    exists = conn.execute(
                        "SELECT 1 FROM blobs WHERE blob_sha256 = ?;",
                        (sha,),
                    ).fetchone()
                    if exists is None:
                        raise LedgerError(
                            "ORPHAN_VECTOR",
                            f"anchor {name} blob {sha!r} is not ingested "
                            "in ledger",
                        )

                existing = conn.execute(
                    "SELECT * FROM anchor_pairs WHERE anchor_id = ?;",
                    (anchor_id,),
                ).fetchone()
                if existing is not None:
                    conn.execute("COMMIT;")
                    return AnchorPair(
                        anchor_id=existing["anchor_id"],
                        pos_blob_a=existing["pos_blob_a"],
                        pos_blob_b=existing["pos_blob_b"],
                        neg_blob_c=existing["neg_blob_c"],
                        min_margin=float(existing["min_margin"]),
                        label=existing["label"],
                        created_at_utc=existing["created_at_utc"],
                    )

                conn.execute(
                    """
                    INSERT INTO anchor_pairs(
                        anchor_id, pos_blob_a, pos_blob_b, neg_blob_c,
                        min_margin, label, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        anchor_id,
                        pos_blob_a,
                        pos_blob_b,
                        neg_blob_c,
                        margin_f,
                        label,
                        now,
                    ),
                )
                conn.execute("COMMIT;")
                return AnchorPair(
                    anchor_id=anchor_id,
                    pos_blob_a=pos_blob_a,
                    pos_blob_b=pos_blob_b,
                    neg_blob_c=neg_blob_c,
                    min_margin=margin_f,
                    label=label,
                    created_at_utc=now,
                )
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def list_receipts(
        self, *, fingerprint: str | None = None
    ) -> list[Receipt]:
        """List sealed receipts ordered by ascending sequence number.

        Args:
            fingerprint: Optional embedder fingerprint ID to filter receipts.

        Returns:
            List of ``Receipt`` records ordered by ``seq ASC``.
        """
        with open_connection(self.path, readonly=True) as conn:
            if fingerprint is None:
                rows = conn.execute(
                    "SELECT * FROM receipts ORDER BY seq ASC;"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM receipts "
                    "WHERE embedder_fingerprint_id = ? ORDER BY seq ASC;",
                    (fingerprint,),
                ).fetchall()
            return [
                Receipt(
                    seq=int(r["seq"]),
                    receipt_id=str(r["receipt_id"]),
                    prev_hash=str(r["prev_hash"]),
                    entry_hash=str(r["entry_hash"]),
                    blob_sha256=str(r["blob_sha256"]),
                    structural_fingerprint=str(r["structural_fingerprint"]),
                    metadata_sha256=str(r["metadata_sha256"]),
                    embedder_fingerprint_id=str(r["embedder_fingerprint_id"]),
                    vector_sha256=str(r["vector_sha256"]),
                    vector_dim=int(r["vector_dim"]),
                    vector_l2_norm=float(r["vector_l2_norm"]),
                    source_path=str(r["source_path"]),
                    created_at_utc=str(r["created_at_utc"]),
                )
                for r in rows
            ]
