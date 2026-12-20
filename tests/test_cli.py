"""End-to-end adversarial CLI tests for subcommands, JSON, and exit codes."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from _fixtures import make_jpeg
from vl_embed_lock.cli import EXIT_CLI_ERROR, EXIT_OK, EXIT_VIOLATION, main


class TestCLI(unittest.TestCase):
    """Test all CLI subcommands, JSON outputs, and fixed exit codes."""

    def setUp(self) -> None:
        """Create temporary asset, ledger, and export paths."""
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.ledger = self.root / "embed.sqlite"
        self.exports = self.root / "exports"

    def tearDown(self) -> None:
        """Remove temporary test directory."""
        self._tmp.cleanup()

    def _run(self, *args: str) -> tuple[int, str, str]:
        """Invoke CLI main() in-process and capture exit code and streams."""
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(list(args))
        return rc, out.getvalue(), err.getvalue()

    def test_cli_exit_code_1_on_bad_args_and_invalid_json(self) -> None:
        """Verify missing CLI flags and duplicate JSON keys exit with 1."""
        rc, _out, err = self._run("init")  # missing --ledger
        self.assertEqual(rc, EXIT_CLI_ERROR)
        self.assertIn("CLI_ERROR", err)

        rc, _out, _err = self._run("init", "--ledger", str(self.ledger))
        self.assertEqual(rc, EXIT_OK)

        # Duplicate JSON key on ingest -> CLI_ERROR (1)
        p = self.assets / "x.jpg"
        p.write_bytes(make_jpeg(32, 32, orientation=1))
        rc, _out, _err = self._run(
            "ingest",
            "--ledger",
            str(self.ledger),
            "--blob",
            str(p),
            "--modality",
            "image",
            "--fingerprint",
            "a" * 64,
            "--metadata",
            '{"a":1,"a":2}',
            "--vector",
            "[1,0,0,0]",
            "--json",
        )
        self.assertEqual(rc, EXIT_CLI_ERROR)

    def test_cli_full_lifecycle_and_violation_exit_code_2(self) -> None:
        """Verify full init-to-query lifecycle and exit code 2 on drift."""
        # 1. init
        rc, out, _ = self._run("init", "--ledger", str(self.ledger), "--json")
        self.assertEqual(rc, EXIT_OK)
        self.assertEqual(json.loads(out)["status"], "OK")

        # 2. register-embedder (using --preprocess-file)
        prep = self.root / "preprocess.py"
        prep.write_text("RESIZE = 224\n", encoding="utf-8")
        rc, out, _ = self._run(
            "register-embedder",
            "--ledger",
            str(self.ledger),
            "--model-id",
            "clip-b32",
            "--model-revision",
            "v1",
            "--preprocess-file",
            str(prep),
            "--dtype",
            "float32",
            "--dim",
            "4",
            "--norm-mode",
            "l2",
            "--device-arch",
            "cpu",
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)
        fp_id = json.loads(out)["embedder"]["fingerprint_id"]

        # 3. ingest 3 images
        shas: list[str] = []
        vecs = ("[1.0,0.0,0.0,0.0]", "[0.8,0.6,0.0,0.0]", "[0.0,0.0,1.0,0.0]")
        labels = ("dog", "dog", "car")
        for idx, (vec, lbl) in enumerate(zip(vecs, labels)):
            img_p = self.assets / f"img{idx}.jpg"
            img_p.write_bytes(
                make_jpeg(64, 48, orientation=1, payload=f"p{idx}".encode())
            )
            rc, out, _ = self._run(
                "ingest",
                "--ledger",
                str(self.ledger),
                "--blob",
                str(img_p),
                "--source-path",
                f"img{idx}.jpg",
                "--modality",
                "image",
                "--fingerprint",
                fp_id,
                "--metadata",
                json.dumps({"label": lbl, "split": "val"}),
                "--vector",
                vec,
                "--json",
            )
            self.assertEqual(rc, EXIT_OK)
            shas.append(json.loads(out)["receipt"]["blob_sha256"])

        # Reject unnormalized vector on CLI with exit code 2
        rc, out, _ = self._run(
            "ingest",
            "--ledger",
            str(self.ledger),
            "--blob",
            str(self.assets / "img0.jpg"),
            "--modality",
            "image",
            "--fingerprint",
            fp_id,
            "--metadata",
            '{"label":"dog","split":"val"}',
            "--vector",
            "[2.0,0.0,0.0,0.0]",
            "--json",
        )
        self.assertEqual(rc, EXIT_VIOLATION)
        self.assertEqual(json.loads(out)["code"], "VECTOR_NORM_DRIFT")

        # 4. add-anchor
        rc, out, _ = self._run(
            "add-anchor",
            "--ledger",
            str(self.ledger),
            "--pos-a",
            shas[0],
            "--pos-b",
            shas[1],
            "--neg-c",
            shas[2],
            "--min-margin",
            "0.5",
            "--label",
            "dog-vs-car",
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)

        # 5. verify + audit-dir
        rc, out, _ = self._run(
            "verify", "--ledger", str(self.ledger), "--json"
        )
        self.assertEqual(rc, EXIT_OK)
        self.assertEqual(json.loads(out)["status"], "PASS")

        rc, out, _ = self._run(
            "audit-dir",
            "--ledger",
            str(self.ledger),
            "--root",
            str(self.assets),
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)
        self.assertEqual(json.loads(out)["status"], "PASS")

        # 6. export + verify-snapshot + diff
        rc, out, _ = self._run(
            "export",
            "--ledger",
            str(self.ledger),
            "--out",
            str(self.exports),
            "--root",
            str(self.assets),
            "--name",
            "s1",
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)
        snap1_dir = json.loads(out)["snapshot_dir"]

        rc, out, _ = self._run(
            "verify-snapshot",
            "--snapshot",
            str(self.exports / "current"),
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)
        self.assertTrue(json.loads(out)["passed"])

        rc, out, _ = self._run(
            "diff",
            "--snapshot-a",
            snap1_dir,
            "--snapshot-b",
            snap1_dir,
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)
        self.assertTrue(json.loads(out)["identical_snapshots"])

        # 7. query with exact prefilter
        rc, out, _ = self._run(
            "query",
            "--ledger",
            str(self.ledger),
            "--vector",
            "[1.0,0.0,0.0,0.0]",
            "--filter",
            "label=car",
            "--top-k",
            "2",
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)
        qdata = json.loads(out)
        self.assertEqual(qdata["prefilter_matched_rows"], 1)
        self.assertEqual(qdata["hits"][0]["source_path"], "img2.jpg")

        # 8. Trigger EXIF flip on disk -> audit-dir & export MUST exit 2!
        (self.assets / "img0.jpg").write_bytes(
            make_jpeg(64, 48, orientation=6, payload=b"p0")
        )
        rc, out, _ = self._run(
            "audit-dir",
            "--ledger",
            str(self.ledger),
            "--root",
            str(self.assets),
            "--json",
        )
        self.assertEqual(rc, EXIT_VIOLATION)
        self.assertIn("EXIF_ORIENTATION_DRIFT", json.loads(out)["codes"])

        rc, out, _ = self._run(
            "export",
            "--ledger",
            str(self.ledger),
            "--out",
            str(self.exports),
            "--root",
            str(self.assets),
            "--json",
        )
        self.assertEqual(rc, EXIT_VIOLATION)

        # 9. Verify plain-text mode (non-JSON) works cleanly
        rc, out, _ = self._run("verify", "--ledger", str(self.ledger))
        self.assertEqual(rc, EXIT_OK)
        self.assertIn("status=PASS", out)

        # 10. Tamper snapshot -> verify-snapshot exits 2
        (Path(snap1_dir) / "SHA256SUMS.txt").write_text(
            "0" * 64 + "  manifest.json\n", encoding="utf-8"
        )
        rc, _out, _ = self._run(
            "verify-snapshot", "--snapshot", snap1_dir, "--json"
        )
        self.assertEqual(rc, EXIT_VIOLATION)

    def test_cli_rollback_subcommand(self) -> None:
        """Verify rollback restores the previous verified snapshot."""
        self._run("init", "--ledger", str(self.ledger))
        rc, out, _ = self._run(
            "register-embedder",
            "--ledger",
            str(self.ledger),
            "--model-id",
            "m",
            "--model-revision",
            "1",
            "--preprocess-sha256",
            "a" * 64,
            "--dtype",
            "float32",
            "--dim",
            "4",
            "--norm-mode",
            "l2",
            "--device-arch",
            "cpu",
            "--json",
        )
        fp_id = json.loads(out)["embedder"]["fingerprint_id"]
        p1 = self.assets / "a.bin"
        p1.write_bytes(b"aaa")
        self._run(
            "ingest",
            "--ledger",
            str(self.ledger),
            "--blob",
            str(p1),
            "--modality",
            "binary",
            "--fingerprint",
            fp_id,
            "--metadata",
            '{"k":1}',
            "--vector",
            "[1,0,0,0]",
        )
        rc, out1, _ = self._run(
            "export",
            "--ledger",
            str(self.ledger),
            "--out",
            str(self.exports),
            "--name",
            "r1",
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)
        sha1 = json.loads(out1)["snapshot_sha256"]

        p2 = self.assets / "b.bin"
        p2.write_bytes(b"bbb")
        self._run(
            "ingest",
            "--ledger",
            str(self.ledger),
            "--blob",
            str(p2),
            "--modality",
            "binary",
            "--fingerprint",
            fp_id,
            "--metadata",
            '{"k":2}',
            "--vector",
            "[0,1,0,0]",
        )
        rc, _out2, _ = self._run(
            "export",
            "--ledger",
            str(self.ledger),
            "--out",
            str(self.exports),
            "--name",
            "r2",
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)

        rc, rb_out, _ = self._run(
            "rollback", "--out", str(self.exports), "--json"
        )
        self.assertEqual(rc, EXIT_OK)
        self.assertEqual(json.loads(rb_out)["snapshot_sha256"], sha1)

    def test_cli_mixed_fingerprint_query_and_diff_exit_2(self) -> None:
        """Verify mixed-space query, verify, and snapshot diff exit with 2."""
        self._run("init", "--ledger", str(self.ledger))
        fps = []
        for rev in ("r1", "r2"):
            rc, out, _ = self._run(
                "register-embedder",
                "--ledger",
                str(self.ledger),
                "--model-id",
                "m",
                "--model-revision",
                rev,
                "--preprocess-sha256",
                "a" * 64,
                "--dtype",
                "float32",
                "--dim",
                "4",
                "--norm-mode",
                "l2",
                "--device-arch",
                "cpu",
                "--json",
            )
            self.assertEqual(rc, EXIT_OK)
            fps.append(json.loads(out)["embedder"]["fingerprint_id"])
            p = self.assets / f"{rev}.bin"
            p.write_bytes(rev.encode("ascii"))
            self._run(
                "ingest",
                "--ledger",
                str(self.ledger),
                "--blob",
                str(p),
                "--modality",
                "binary",
                "--fingerprint",
                fps[-1],
                "--metadata",
                '{"k":1}',
                "--vector",
                "[1,0,0,0]",
            )

        # Mixed query without --fingerprint -> exit 2
        rc, out, _ = self._run(
            "query",
            "--ledger",
            str(self.ledger),
            "--vector",
            "[1,0,0,0]",
            "--json",
        )
        self.assertEqual(rc, EXIT_VIOLATION)
        self.assertEqual(
            json.loads(out)["code"], "UNALIGNED_MIXED_FINGERPRINTS"
        )

        # Verify --fingerprint mismatch -> exit 2
        rc, out, _ = self._run(
            "verify",
            "--ledger",
            str(self.ledger),
            "--fingerprint",
            fps[0],
            "--json",
        )
        self.assertEqual(rc, EXIT_VIOLATION)
        self.assertIn(
            "EMBEDDER_FINGERPRINT_MISMATCH", json.loads(out)["codes"]
        )

        # Export each fingerprint separately, then diff -> exit 2
        rc, o1, _ = self._run(
            "export",
            "--ledger",
            str(self.ledger),
            "--out",
            str(self.exports),
            "--fingerprint",
            fps[0],
            "--name",
            "f1",
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)
        rc, o2, _ = self._run(
            "export",
            "--ledger",
            str(self.ledger),
            "--out",
            str(self.exports),
            "--fingerprint",
            fps[1],
            "--name",
            "f2",
            "--json",
        )
        self.assertEqual(rc, EXIT_OK)
        rc, diff_out, _ = self._run(
            "diff",
            "--snapshot-a",
            json.loads(o1)["snapshot_dir"],
            "--snapshot-b",
            json.loads(o2)["snapshot_dir"],
            "--json",
        )
        self.assertEqual(rc, EXIT_VIOLATION)
        self.assertIn(
            "EMBEDDER_FINGERPRINT_MISMATCH", json.loads(diff_out)["codes"]
        )


if __name__ == "__main__":
    unittest.main()
