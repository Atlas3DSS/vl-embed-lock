"""Command-line interface for vl-embed-lock (exit codes: 0=OK, 1=CLI_ERROR, 2=VIOLATION)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .audit import audit_workspace, diff_snapshots, verify_ledger
from .canonical import CanonicalJSONError, sha256_file, strict_json_loads
from .ledger import EmbedderFingerprint, EmbedLedger, LedgerError
from .query import query_ledger
from .snapshot import export_snapshot, rollback_snapshot, verify_snapshot

EXIT_OK = 0
EXIT_CLI_ERROR = 1
EXIT_VIOLATION = 2


class _CLIArgumentError(Exception):
    """Internal exception mapping argparse errors cleanly to exit code 1."""


class _StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise _CLIArgumentError(message)


def _emit(payload: dict[str, Any], *, as_json: bool, text_lines: list[str]) -> None:
    if as_json:
        sys.stdout.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    else:
        sys.stdout.write("\n".join(text_lines) + "\n")


def _load_json_arg(inline: str | None, file_path: str | None, label: str) -> Any:
    if (inline is None) == (file_path is None):
        raise _CLIArgumentError(f"provide exactly one of --{label} or --{label}-file")
    if file_path is not None:
        raw = Path(file_path).read_bytes()
    else:
        assert inline is not None
        raw = inline
    return strict_json_loads(raw)


def _parse_filter_pairs(pairs: list[str] | None, filters_json: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if filters_json is not None:
        parsed = strict_json_loads(filters_json)
        if not isinstance(parsed, dict):
            raise _CLIArgumentError("--filters-json must decode to a JSON object")
        out.update(parsed)
    for item in pairs or []:
        if "=" not in item:
            raise _CLIArgumentError(f"invalid --filter {item!r}; expected KEY=VALUE")
        key, raw_val = item.split("=", 1)
        if not key:
            raise _CLIArgumentError(f"empty key in --filter {item!r}")
        try:
            val = strict_json_loads(raw_val)
        except CanonicalJSONError:
            val = raw_val
        out[key] = val
    return out


def _add_json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON output.",
    )


def build_parser() -> _StrictArgumentParser:
    parser = _StrictArgumentParser(
        prog="vl-embed",
        description="Atomic content-addressed ledger, 0.1s drift bisector, and snapshot lock.",
    )
    parser.add_argument("--json", action="store_true", default=False, help="Emit JSON output.")
    sub = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Initialize an append-only SQLite WAL embedding ledger.")
    p_init.add_argument("--ledger", required=True, help="Path to SQLite ledger file.")
    _add_json_flag(p_init)

    # register-embedder
    p_reg = sub.add_parser("register-embedder", help="Register an immutable embedder fingerprint.")
    p_reg.add_argument("--ledger", required=True, help="Path to SQLite ledger file.")
    p_reg.add_argument("--model-id", required=True, help="Model identifier.")
    p_reg.add_argument("--model-revision", required=True, help="Pinned model revision or SHA.")
    p_reg.add_argument("--preprocess-sha256", default=None, help="SHA-256 of preprocessing code/config.")
    p_reg.add_argument("--preprocess-file", default=None, help="Hash this file as preprocess_sha256.")
    p_reg.add_argument("--dtype", required=True, help="Embedder dtype (e.g. float32, float16).")
    p_reg.add_argument("--dim", required=True, type=int, help="Exact vector dimension.")
    p_reg.add_argument("--norm-mode", required=True, choices=("l2", "raw"), help="Norm contract.")
    p_reg.add_argument("--device-arch", required=True, help="Device architecture tag (e.g. cpu, cuda-sm89).")
    _add_json_flag(p_reg)

    # ingest
    p_ing = sub.add_parser("ingest", help="Atomically seal one blob, metadata object, and vector.")
    p_ing.add_argument("--ledger", required=True, help="Path to SQLite ledger file.")
    p_ing.add_argument("--blob", required=True, help="Path to input blob file.")
    p_ing.add_argument(
        "--modality",
        required=True,
        choices=("image", "mesh", "audio", "text", "binary"),
        help="Blob modality.",
    )
    p_ing.add_argument("--fingerprint", required=True, help="Registered embedder fingerprint_id.")
    p_ing.add_argument("--metadata", default=None, help="Inline strict JSON object.")
    p_ing.add_argument("--metadata-file", default=None, help="Path to JSON object file.")
    p_ing.add_argument("--vector", default=None, help="Inline JSON float array.")
    p_ing.add_argument("--vector-file", default=None, help="Path to JSON float array file.")
    p_ing.add_argument("--source-path", default=None, help="Logical relative path for workspace audits.")
    p_ing.add_argument("--expected-seq", type=int, default=None, help="Optional CAS tip sequence guard.")
    p_ing.add_argument("--expected-vector-sha256", default=None, help="Optional exact vector SHA-256 guard.")
    _add_json_flag(p_ing)

    # add-anchor
    p_anc = sub.add_parser("add-anchor", help="Register a deterministic alignment anchor triplet.")
    p_anc.add_argument("--ledger", required=True, help="Path to SQLite ledger file.")
    p_anc.add_argument("--pos-a", required=True, help="Positive anchor blob SHA-256 A.")
    p_anc.add_argument("--pos-b", required=True, help="Positive pair blob SHA-256 B.")
    p_anc.add_argument("--neg-c", required=True, help="Negative contrast blob SHA-256 C.")
    p_anc.add_argument("--min-margin", type=float, default=0.2, help="Minimum cos(a,b) - cos(a,c) margin.")
    p_anc.add_argument("--label", default="", help="Optional human label for the anchor.")
    _add_json_flag(p_anc)

    # verify
    p_ver = sub.add_parser("verify", help="Verify ledger chain, triggers, vectors, schema, and anchors.")
    p_ver.add_argument("--ledger", required=True, help="Path to SQLite ledger file.")
    p_ver.add_argument("--fingerprint", default=None, help="Require all receipts match this fingerprint.")
    p_ver.add_argument("--allow-mixed", action="store_true", help="Allow multiple embedder fingerprints.")
    p_ver.add_argument("--ignore-schema-drift", action="store_true", help="Skip metadata schema consistency check.")
    _add_json_flag(p_ver)

    # audit-dir
    p_aud = sub.add_parser("audit-dir", help="Audit on-disk workspace files against the ledger.")
    p_aud.add_argument("--ledger", required=True, help="Path to SQLite ledger file.")
    p_aud.add_argument("--root", required=True, help="Workspace root directory for source_path lookup.")
    p_aud.add_argument("--fingerprint", default=None, help="Require all receipts match this fingerprint.")
    p_aud.add_argument("--allow-mixed", action="store_true", help="Allow multiple embedder fingerprints.")
    p_aud.add_argument("--ignore-schema-drift", action="store_true", help="Skip metadata schema consistency check.")
    _add_json_flag(p_aud)

    # diff
    p_dif = sub.add_parser("diff", help="Diff two exported snapshots.")
    p_dif.add_argument("--snapshot-a", required=True, help="Path to baseline snapshot directory.")
    p_dif.add_argument("--snapshot-b", required=True, help="Path to comparison snapshot directory.")
    _add_json_flag(p_dif)

    # export
    p_exp = sub.add_parser("export", help="Commit-or-keep atomic snapshot export (.npy + JSONL + manifest).")
    p_exp.add_argument("--ledger", required=True, help="Path to SQLite ledger file.")
    p_exp.add_argument("--out", required=True, help="Output snapshot root directory.")
    p_exp.add_argument("--fingerprint", default=None, help="Export strictly this embedder fingerprint.")
    p_exp.add_argument("--name", default=None, help="Optional immutable snapshot directory name.")
    p_exp.add_argument("--root", default=None, help="Optional workspace dir to audit before export.")
    p_exp.add_argument("--ignore-schema-drift", action="store_true", help="Skip metadata schema consistency check.")
    _add_json_flag(p_exp)

    # verify-snapshot
    p_vs = sub.add_parser("verify-snapshot", help="Verify an exported snapshot directory.")
    p_vs.add_argument("--snapshot", required=True, help="Path to snapshot directory (or current symlink).")
    _add_json_flag(p_vs)

    # rollback
    p_rb = sub.add_parser("rollback", help="Atomically roll back current snapshot pointer.")
    p_rb.add_argument("--out", required=True, help="Snapshot root directory containing current/previous links.")
    p_rb.add_argument("--target", default=None, help="Optional snapshot directory name under snapshots/.")
    _add_json_flag(p_rb)

    # query
    p_qry = sub.add_parser("query", help="Exact metadata prefilter + single-space cosine search.")
    p_qry.add_argument("--ledger", required=True, help="Path to SQLite ledger file.")
    p_qry.add_argument("--vector", default=None, help="Inline JSON query vector.")
    p_qry.add_argument("--vector-file", default=None, help="Path to JSON query vector file.")
    p_qry.add_argument("--filter", action="append", default=None, help="Exact metadata filter KEY=VAL (repeatable).")
    p_qry.add_argument("--filters-json", default=None, help="JSON object of exact metadata filters.")
    p_qry.add_argument("--fingerprint", default=None, help="Embedder fingerprint to query.")
    p_qry.add_argument("--top-k", type=int, default=10, help="Maximum hits to return.")
    _add_json_flag(p_qry)

    return parser


def _format_audit_lines(report_dict: dict[str, Any]) -> list[str]:
    lines = [
        f"status={report_dict['status']} receipts={report_dict['receipt_count']} "
        f"findings={report_dict['finding_count']} elapsed_ms={report_dict['elapsed_ms']}"
    ]
    for f in report_dict["findings"]:
        loc = f" seq={f['seq']}" if "seq" in f else ""
        src = f" path={f['source_path']}" if "source_path" in f else ""
        lines.append(f"  [{f['code']}]{loc}{src}: {f['message']}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except _CLIArgumentError as exc:
        sys.stderr.write(f"CLI_ERROR: {exc}\n")
        return EXIT_CLI_ERROR

    as_json = bool(getattr(args, "json", False))
    cmd = args.command

    try:
        if cmd == "init":
            ledger = EmbedLedger(args.ledger)
            path = ledger.init()
            payload = {"status": "OK", "ledger": str(path)}
            _emit(payload, as_json=as_json, text_lines=[f"initialized ledger: {path}"])
            return EXIT_OK

        if cmd == "register-embedder":
            if (args.preprocess_sha256 is None) == (args.preprocess_file is None):
                raise _CLIArgumentError("provide exactly one of --preprocess-sha256 or --preprocess-file")
            if args.preprocess_file is not None:
                prep_sha, _ = sha256_file(args.preprocess_file)
            else:
                prep_sha = str(args.preprocess_sha256)
            fp = EmbedderFingerprint(
                model_id=args.model_id,
                model_revision=args.model_revision,
                preprocess_sha256=prep_sha,
                dtype=args.dtype,
                dim=args.dim,
                norm_mode=args.norm_mode,
                device_arch=args.device_arch,
            )
            fp_id = EmbedLedger(args.ledger).register_embedder(fp)
            payload = {"status": "OK", "embedder": fp.to_record_dict()}
            _emit(payload, as_json=as_json, text_lines=[f"embedder registered: {fp_id}"])
            return EXIT_OK

        if cmd == "ingest":
            meta_obj = _load_json_arg(args.metadata, args.metadata_file, "metadata")
            vec_obj = _load_json_arg(args.vector, args.vector_file, "vector")
            receipt = EmbedLedger(args.ledger).ingest(
                blob_path=args.blob,
                modality=args.modality,
                metadata=meta_obj,
                embedder_fingerprint_id=args.fingerprint,
                vector=vec_obj,
                source_path=args.source_path,
                expected_seq=args.expected_seq,
                expected_vector_sha256=args.expected_vector_sha256,
            )
            payload = {"status": "OK", "receipt": receipt.to_dict()}
            _emit(
                payload,
                as_json=as_json,
                text_lines=[
                    f"ingested seq={receipt.seq} receipt={receipt.receipt_id} "
                    f"blob={receipt.blob_sha256[:12]} struct={receipt.structural_fingerprint[:12]}"
                ],
            )
            return EXIT_OK

        if cmd == "add-anchor":
            anchor = EmbedLedger(args.ledger).add_anchor_pair(
                args.pos_a,
                args.pos_b,
                args.neg_c,
                min_margin=args.min_margin,
                label=args.label,
            )
            payload = {"status": "OK", "anchor": anchor.to_dict()}
            _emit(
                payload,
                as_json=as_json,
                text_lines=[f"anchor registered: {anchor.anchor_id} min_margin={anchor.min_margin}"],
            )
            return EXIT_OK

        if cmd == "verify":
            report = verify_ledger(
                args.ledger,
                expected_fingerprint=args.fingerprint,
                allow_mixed_fingerprints=args.allow_mixed,
                check_metadata_schema=not args.ignore_schema_drift,
            )
            payload = report.to_dict()
            _emit(payload, as_json=as_json, text_lines=_format_audit_lines(payload))
            return EXIT_OK if report.passed else EXIT_VIOLATION

        if cmd == "audit-dir":
            report = audit_workspace(
                args.ledger,
                args.root,
                expected_fingerprint=args.fingerprint,
                allow_mixed_fingerprints=args.allow_mixed,
                check_metadata_schema=not args.ignore_schema_drift,
            )
            payload = report.to_dict()
            _emit(payload, as_json=as_json, text_lines=_format_audit_lines(payload))
            return EXIT_OK if report.passed else EXIT_VIOLATION

        if cmd == "diff":
            res = diff_snapshots(args.snapshot_a, args.snapshot_b)
            lines = [
                f"status={res['status']} identical={res.get('identical_snapshots', False)} "
                f"added={len(res.get('added_keys', []))} removed={len(res.get('removed_keys', []))} "
                f"changed={len(res.get('changed_rows', []))}"
            ]
            for f in res.get("findings", []):
                lines.append(f"  [{f['code']}]: {f['message']}")
            _emit(res, as_json=as_json, text_lines=lines)
            return EXIT_OK if res["passed"] else EXIT_VIOLATION

        if cmd == "export":
            res = export_snapshot(
                args.ledger,
                args.out,
                fingerprint=args.fingerprint,
                snapshot_name=args.name,
                check_workspace_dir=args.root,
                check_metadata_schema=not args.ignore_schema_drift,
            )
            payload = {"status": "PASS", **res.to_dict()}
            _emit(
                payload,
                as_json=as_json,
                text_lines=[
                    f"exported snapshot={res.snapshot_sha256} rows={res.row_count} "
                    f"dim={res.vector_dim} current={res.current_link}"
                ],
            )
            return EXIT_OK

        if cmd == "verify-snapshot":
            ver = verify_snapshot(args.snapshot)
            payload = ver.to_dict()
            lines = [
                f"status={ver.status} rows={ver.row_count} snapshot={ver.snapshot_sha256}"
            ]
            for f in ver.findings:
                lines.append(f"  [{f.code}]: {f.message}")
            _emit(payload, as_json=as_json, text_lines=lines)
            return EXIT_OK if ver.passed else EXIT_VIOLATION

        if cmd == "rollback":
            rb = rollback_snapshot(args.out, target_snapshot=args.target)
            payload = {"status": "OK", **rb}
            _emit(
                payload,
                as_json=as_json,
                text_lines=[f"rolled back current -> {rb['rolled_back_to']} ({rb['snapshot_sha256']})"],
            )
            return EXIT_OK

        if cmd == "query":
            vec_obj = _load_json_arg(args.vector, args.vector_file, "vector")
            filters = _parse_filter_pairs(args.filter, args.filters_json)
            qres = query_ledger(
                args.ledger,
                vec_obj,
                filters=filters,
                fingerprint=args.fingerprint,
                top_k=args.top_k,
            )
            payload = {"status": "PASS", **qres.to_dict()}
            lines = [
                f"space={qres.embedder_fingerprint_id[:12]} matched={qres.prefilter_matched_rows}/"
                f"{qres.total_space_rows} hits={len(qres.hits)}"
            ]
            for h in qres.hits:
                lines.append(
                    f"  #{h.rank} score={h.score:.6f} seq={h.seq} path={h.source_path}"
                )
            _emit(payload, as_json=as_json, text_lines=lines)
            return EXIT_OK

        raise _CLIArgumentError(f"unknown command: {cmd}")

    except LedgerError as exc:
        err_payload = {"status": "FAIL", "code": exc.code, "message": exc.message}
        if as_json:
            sys.stdout.write(json.dumps(err_payload, sort_keys=True, indent=2) + "\n")
        else:
            sys.stderr.write(f"VIOLATION [{exc.code}]: {exc.message}\n")
        return EXIT_VIOLATION
    except (CanonicalJSONError, _CLIArgumentError, ValueError, OSError) as exc:
        err_payload = {"status": "CLI_ERROR", "message": str(exc)}
        if as_json:
            sys.stdout.write(json.dumps(err_payload, sort_keys=True, indent=2) + "\n")
        else:
            sys.stderr.write(f"CLI_ERROR: {exc}\n")
        return EXIT_CLI_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
