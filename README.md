# vl-embed-lock

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

Atomic content-addressed ledger, sub-second drift bisector, and commit-or-keep snapshot lock for image and multimodal embeddings plus metadata.

## Scope Boundary

This toolset cannot turn a weak vision or multimodal encoder into a stronger one. It eliminates silent alignment and drift corruption across `image`, `mesh`, `audio`, `text`, and `binary` embedding pipelines. It stops EXIF orientation flips, overwritten source bytes, preprocess or model changes, dtype and norm drift, orphan rows, NaN or zero-norm or collapsed vectors, and stale metadata joins from silently poisoning retrieval.

Python 3.10+ pure stdlib. Zero required third-party dependencies. Optional `numpy` speeds up batch cosine search, while the built-in pure-stdlib `.npy` v1.0 float32 writer produces standard arrays directly loadable by `numpy.load()`.

## Install

```sh
pip install -e .
```

Or run directly with no install:

```sh
python3 -m vl_embed_lock --help
```

## Core Features (MVE)

### 1. Canonical Hashing, Strict JSON, and Header Fingerprints (`vl_embed_lock.canonical`)

- **What breaks without it:** A re-saved JPEG flips EXIF Orientation (`1` to `6`), a PNG changes bit depth, or metadata ships duplicate keys or `-0.0`, shifting vectors with no error.
- **What it does:** Hashes blob bytes with SHA-256, parses JPEG EXIF Orientation (`0x0112`, little-endian `II` and big-endian `MM`), PNG `IHDR`/`eXIf`, BMP, WebP, WAV/FLAC, STL/OBJ/PLY/GLB, and text newlines in pure stdlib, and enforces strict RFC-8259 canonical JSON.
- **How to call it:** `from vl_embed_lock import fingerprint_blob_file, canonical_json_dumps, strict_json_loads`

### 2. Append-Only SQLite WAL Ledger (`vl_embed_lock.ledger`)

- **What breaks without it:** In-place overwrites erase history, crashes leave orphan rows, and model or preprocessing changes mix incompatible vector spaces.
- **What it does:** Seals `(blob_sha256, structural_fingerprint, metadata_sha256, embedder_fingerprint_id, vector_sha256)` into a SQLite WAL hash chain with `PRAGMA foreign_keys=ON`, `BEFORE UPDATE`/`BEFORE DELETE` immutability triggers, CAS sequence checks, and vector validation.
- **How to call it:** `EmbedLedger("embed.sqlite").ingest(blob_path=..., modality="image", metadata=..., embedder_fingerprint_id=..., vector=...)`

### 3. Fail-Closed Drift and Collapse Bisector (`vl_embed_lock.audit`)

- **What breaks without it:** Retrieval degrades silently after an asset edit, norm shift, or encoder collapse, wasting a day locating bad rows.
- **What it does:** Audits triggers, hash chain, foreign keys, vector invariants, metadata schema, pairwise cosine collapse, anchor margins, and on-disk headers in milliseconds, returning `PASS`, `FAIL`, or `UNALIGNED` with exact row numbers and codes.
- **How to call it:** `verify_ledger("embed.sqlite")` and `audit_workspace("embed.sqlite", "./assets")`

### 4. Commit-or-Keep Atomic Snapshot Export (`vl_embed_lock.snapshot`)

- **What breaks without it:** A failed rebuild overwrites the live `.npy` matrix or metadata file mid-write, breaking readers immediately.
- **What it does:** Preflights the ledger, stages byte-deterministic `embeddings.npy` (v1.0 `<f4`), `aligned_rows.jsonl`, `manifest.json`, and `SHA256SUMS.txt`, fsyncs and verifies staging, and atomically swaps `current` while keeping `previous` for rollback.
- **How to call it:** `export_snapshot("embed.sqlite", "./exports")` and `rollback_snapshot("./exports")`

### 5. Exact Prefilter Single-Space Query (`vl_embed_lock.query`)

- **What breaks without it:** Searching an unfiltered or mixed-model store returns plausible-looking cosine scores across incompatible vector spaces.
- **What it does:** Runs exact type-strict structured metadata filters before cosine scoring inside one verified embedder fingerprint, failing closed with `UNALIGNED_MIXED_FINGERPRINTS` if spaces are mixed.
- **How to call it:** `query_ledger("embed.sqlite", query_vec, filters={"split": "val"}, top_k=5)`

## CLI Subcommands (MVE)

Exit codes are fixed for CI pipelines: `0` = OK (`PASS`), `1` = `CLI_ERROR`, `2` = `INTEGRITY_OR_DRIFT_VIOLATION` (`FAIL` or `UNALIGNED`). Every subcommand supports `--json`.

### `vl-embed init`

- **What breaks without it:** Ad-hoc databases omit foreign keys and immutability triggers.
- **What it does:** Creates a SQLite WAL ledger with schema, genesis metadata, and update/delete abort triggers on every table.
- **How to call it:** `vl-embed init --ledger embed.sqlite`

### `vl-embed register-embedder`

- **What breaks without it:** Weight updates, transform edits, or `float32` to `float16` switches silently mix vector spaces.
- **What it does:** Hashes `(model_id, model_revision, preprocess_sha256, dtype, dim, norm_mode, device_arch)` into an immutable `fingerprint_id`.
- **How to call it:** `vl-embed register-embedder --ledger embed.sqlite --model-id clip-vit-b32 --model-revision rev1 --preprocess-sha256 <sha> --dtype float32 --dim 512 --norm-mode l2 --device-arch cpu`

### `vl-embed ingest`

- **What breaks without it:** NaNs, zero vectors, unnormalized embeddings, duplicate JSON keys, or wrong dimensions slip into storage.
- **What it does:** Validates strict JSON metadata, structural blob headers, and vector invariants, then appends one hash-chained receipt atomically.
- **How to call it:** `vl-embed ingest --ledger embed.sqlite --blob assets/a.jpg --source-path a.jpg --modality image --fingerprint <fp_id> --metadata '{"label":"chair","split":"val"}' --vector '[0.6,0.8,0.0,0.0]'`

### `vl-embed add-anchor`

- **What breaks without it:** Semantic drift passes byte and norm checks while pulling positive pairs closer to negatives.
- **What it does:** Pins a `(pos_a, pos_b, neg_c, min_margin)` triplet over ingested blobs so audits enforce `cos(pos_a, pos_b) - cos(pos_a, neg_c) >= min_margin`.
- **How to call it:** `vl-embed add-anchor --ledger embed.sqlite --pos-a <sha_a> --pos-b <sha_b> --neg-c <sha_c> --min-margin 0.25 --label same-class`

### `vl-embed verify`

- **What breaks without it:** Dropped triggers, tampered rows, orphan metadata, schema drift, vector collapse, or failed anchors go unnoticed.
- **What it does:** Verifies all 12 immutability triggers, hash chain, foreign keys, vectors, metadata schema, collapse stats, and anchor margins.
- **How to call it:** `vl-embed verify --ledger embed.sqlite --json`

### `vl-embed audit-dir`

- **What breaks without it:** Someone rotates, re-encodes, overwrites, or deletes an asset on disk after embedding.
- **What it does:** Runs full ledger verification plus on-disk checks for `MISSING_BLOB_ON_DISK`, `EXIF_ORIENTATION_DRIFT`, `IMAGE_HEADER_DRIFT`, and `BLOB_BYTES_DRIFT`.
- **How to call it:** `vl-embed audit-dir --ledger embed.sqlite --root ./assets --json`

### `vl-embed export`

- **What breaks without it:** Exporting a broken or mixed-space ledger overwrites the working serving bundle.
- **What it does:** Preflights the ledger, writes deterministic `embeddings.npy`, `aligned_rows.jsonl`, `manifest.json`, and `SHA256SUMS.txt` in staging, verifies them, and atomically flips `current`.
- **How to call it:** `vl-embed export --ledger embed.sqlite --out ./exports --root ./assets`

### `vl-embed verify-snapshot`

- **What breaks without it:** Partial transfers or bit flips break downstream NumPy or vector DB loaders silently.
- **What it does:** Re-checks `SHA256SUMS.txt`, `manifest.json`, `.npy` shape and values, and every row's metadata and vector SHA-256.
- **How to call it:** `vl-embed verify-snapshot --snapshot ./exports/current --json`

### `vl-embed diff`

- **What breaks without it:** Manual index comparisons miss embedder switches or per-row vector shifts.
- **What it does:** Verifies both snapshots, flags `EMBEDDER_FINGERPRINT_MISMATCH` if spaces differ, and lists added, removed, and changed rows with cosine deltas.
- **How to call it:** `vl-embed diff --snapshot-a ./exports/snapshots/snap-a --snapshot-b ./exports/snapshots/snap-b --json`

### `vl-embed rollback`

- **What breaks without it:** Recovering from a bad upstream data batch forces a full re-index.
- **What it does:** Verifies the target snapshot (default `previous`) and atomically swaps `current` back to it.
- **How to call it:** `vl-embed rollback --out ./exports`

### `vl-embed query`

- **What breaks without it:** Mixed vector spaces or loose metadata joins return silent garbage scores.
- **What it does:** Enforces single-space isolation, runs exact structured metadata prefiltering, and ranks matching rows by cosine similarity.
- **How to call it:** `vl-embed query --ledger embed.sqlite --vector '[0.6,0.8,0.0,0.0]' --filter split=val --top-k 5 --json`

## Violation Codes

| Code | Status | Trigger |
|---|---|---|
| `CHAIN_TAMPER` | `FAIL` | Hash-chain break, sequence gap, or tampered row bytes |
| `TRIGGER_MISSING` | `FAIL` | Missing or altered SQLite immutability trigger |
| `ORPHAN_VECTOR` | `FAIL` | Receipt missing a parent row, FK failure, or unlinked blob |
| `ORPHAN_METADATA` | `FAIL` | Unreferenced metadata record or row count mismatch |
| `MISSING_BLOB_ON_DISK` | `FAIL` | Sealed `source_path` missing on disk during workspace audit |
| `BLOB_BYTES_DRIFT` | `FAIL` | On-disk SHA-256 differs from sealed receipt |
| `EXIF_ORIENTATION_DRIFT` | `FAIL` | Image EXIF Orientation (`0x0112`) changed on disk |
| `IMAGE_HEADER_DRIFT` | `FAIL` | Image format, width, height, bit depth, or color type changed |
| `METADATA_SCHEMA_DRIFT` | `FAIL` | Metadata keys or value types drifted from ledger baseline |
| `VECTOR_NAN_INF` | `FAIL` | Vector contains `NaN` or `Inf` |
| `VECTOR_ZERO_NORM` | `FAIL` | Vector L2 norm is at or below epsilon |
| `VECTOR_NORM_DRIFT` | `FAIL` | `l2` vector drifts outside unit-norm tolerance |
| `VECTOR_DIM_MISMATCH` | `FAIL` | Vector dimension or byte length disagrees with embedder |
| `EMBEDDER_FINGERPRINT_MISMATCH` | `UNALIGNED` | Mixed or unexpected embedder space without explicit isolation |
| `VECTOR_COLLAPSE` | `UNALIGNED` | Distinct blobs collapse to near-constant pairwise cosine |
| `ANCHOR_ALIGNMENT_COLLAPSE` | `UNALIGNED` | Anchor triplet margin `cos(a,b) - cos(a,c)` dropped below floor |

## Opt-In Integration Hooks

`vl-embed-lock` writes standard SQLite, JSONL, and NumPy `.npy` v1.0 files with no vendor lock-in:

- **Python / PyTorch encoders:** Pass `tensor.detach().cpu().float().tolist()` (or a 1D `numpy.ndarray`) into `EmbedLedger.ingest(...)` and pin your transform file with `--preprocess-file preprocess.py`.
- **NumPy:** Load any verified snapshot directly with `vecs = numpy.load("exports/current/embeddings.npy")` alongside `exports/current/aligned_rows.jsonl`.
- **FAISS:** After `verify_snapshot("exports/current")` passes, pass `numpy.load(...)` straight to `faiss.IndexFlatIP(dim).add(vecs)` keyed by `row_index`.
- **Qdrant (or other vector DBs):** Upsert verified rows from `aligned_rows.jsonl` + `embeddings.npy` using `receipt_id` for provenance and `embedder_fingerprint_id` as the collection guard.
- **Optional Atlas ecosystem pointer:** Users running retrieval or inference workloads on [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) can consume the verified `exports/current` directory directly as a read-only bundle; `vl-embed-lock` has no dependency on it and runs standalone anywhere.

## License

MIT. See [LICENSE](LICENSE).
