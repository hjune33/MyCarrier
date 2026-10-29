"""Toy PNGs test data gates only; they are not carrier/model evidence."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

# Support discovery from the repository root as well as the baseline folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from augmentation_data import audit_manifest, gallery_sets
from compare_augmentation import main


class DataGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "manifest.json"
        self.rows = []
        for index, (iid, carrier, role) in enumerate([
            ("g1", "one", "gallery"), ("g2", "two", "gallery"),
            ("a1", "one", "ai"), ("a2", "two", "ai"), ("q1", "one", "query")
        ]):
            pixels = np.random.default_rng(index).integers(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(self.root / f"{iid}.png")
            row = dict(image_id=iid, carrier_id=carrier, role=role, path=f"{iid}.png",
                       kind="ai" if role == "ai" else "real", identity_verified=True,
                       capture_id=iid, source_id=iid, independence_verified=True)
            if role == "ai":
                row.update(generation_reference_ids=["g1" if carrier == "one" else "g2"], lineage_complete=True)
            self.rows.append(row)
        self.manifest = dict(schema_version=1, protocol_reviewed=True, images=self.rows)

    def tearDown(self):
        self.tmp.cleanup()

    def audit(self):
        self.path.write_text(json.dumps(self.manifest))
        return audit_manifest(self.path)[1]

    def assert_blocked(self, fragment):
        result = self.audit()
        self.assertEqual(result["status"], "blocked")
        self.assertTrue(any(fragment in error for error in result["errors"]), result)

    def test_valid_ab_and_unavailable_control(self):
        result = self.audit()
        self.assertEqual(result["status"], "ready")
        self.assertFalse(result["control_available"])
        galleries = gallery_sets(self.manifest)
        self.assertEqual(galleries["A"]["one"], ["g1"])
        self.assertEqual(galleries["B"]["one"], ["g1", "a1"])

    def test_query_reference_leakage(self):
        self.rows[2]["generation_reference_ids"] = ["q1"]
        self.assert_blocked("query leakage")

    def test_reference_must_resolve_and_match_identity(self):
        self.rows[2]["generation_reference_ids"] = ["absent"]
        self.assert_blocked("unresolved")
        self.rows[2]["generation_reference_ids"] = ["g2"]
        self.assert_blocked("wrong identity")

    def test_incomplete_lineage_rejected(self):
        self.rows[2]["lineage_complete"] = False
        self.assert_blocked("complete generation")

    def test_ai_cannot_gain_a_real_source_unavailable_to_baseline(self):
        self.rows[0]["role"] = "generation_reference"
        self.assert_blocked("must be in baseline A")

    def test_file_and_rgb_duplicates_rejected(self):
        self.rows[4]["path"] = "g1.png"
        self.assert_blocked("Duplicate input")
        self.rows[4]["path"] = "q1.png"
        with Image.open(self.root / "g1.png") as image:
            image.save(self.root / "q1.png", compress_level=0)
        self.assert_blocked("Duplicate input")

    def test_near_duplicate_requires_evidence(self):
        with Image.open(self.root / "g1.png") as image:
            pixels = np.array(image)
        pixels[0, 0, 0] ^= 1
        Image.fromarray(pixels).save(self.root / "q1.png")
        self.assert_blocked("Near-duplicate review required")
        self.manifest["reviewed_distinct_pairs"] = [dict(image_ids=["q1", "g1"], evidence="Toy test only")]
        self.assertEqual(self.audit()["status"], "ready")

    def test_shared_source_or_session_rejected(self):
        self.rows[4]["capture_id"] = "g1"
        self.assert_blocked("shared capture_id")
        self.rows[4]["capture_id"] = "q1"
        self.rows[4]["source_id"] = "g1"
        self.assert_blocked("shared source_id")

    def test_numeric_and_whitespace_source_ids_rejected(self):
        for value in [0, " ", " clip1 "]:
            self.rows[0]["source_id"] = value
            self.assert_blocked("requires capture_id")

    def test_exploratory_mode_still_rejects_shared_source(self):
        self.manifest["query_protocol"] = "source_disjoint_exploratory"
        self.rows[4]["capture_id"] = "g1"
        self.assertEqual(self.audit()["status"], "ready")
        self.rows[4]["source_id"] = "g1"
        self.assert_blocked("shared source_id")

    def test_missing_corrupt_and_wrong_sha_fail(self):
        (self.root / "q1.png").unlink()
        self.assert_blocked("missing/unreadable")
        (self.root / "q1.png").write_text("not an image")
        self.assert_blocked("missing/unreadable")
        self.rows[0]["sha256"] = "0" * 64
        self.assert_blocked("SHA-256 mismatch")

    def test_unverified_identity_session_and_query_rejected(self):
        self.rows[0]["identity_verified"] = False
        self.assert_blocked("identity/mapping unverified")
        self.rows[0]["identity_verified"] = True
        self.rows[0]["capture_id"] = "unverified"
        self.assert_blocked("requires capture_id")
        self.rows[4]["independence_verified"] = False
        self.assert_blocked("query independence")

    def test_matched_control_counts(self):
        for i in [0, 1]:
            row = dict(self.rows[i], image_id=f"c{i}", role="control", path=f"c{i}.png", source_id=f"c{i}")
            Image.fromarray(np.random.default_rng(i + 10).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(self.root / row["path"])
            self.rows.append(row)
        result = self.audit()
        self.assertEqual(result["status"], "ready")
        self.assertTrue(result["control_available"])
        self.assertEqual(gallery_sets(self.manifest, True)["C"]["one"], ["g1", "c0"])
        self.rows.pop()
        self.assertFalse(self.audit()["control_available"])

    def test_blocked_cli_does_not_claim_model_inference(self):
        self.rows[4]["independence_verified"] = False
        self.audit()
        out = self.root / "blocked"
        self.assertEqual(main(["--manifest", str(self.path), "--output-dir", str(out)]), 2)
        run = json.loads((out / "execution.json").read_text())
        self.assertEqual(run["status"], "blocked_data")
        self.assertFalse(run["model_forward_executed"])
        self.assertFalse((out / "query_results.csv").exists())

    def test_audit_only_snapshots_manifest_and_records_code_without_inference(self):
        self.audit()
        manifest_bytes = self.path.read_bytes()
        out = self.root / "audit_only"
        self.assertEqual(main(["--manifest", str(self.path), "--output-dir", str(out), "--audit-only"]), 0)
        self.assertEqual((out / "manifest.snapshot.json").read_bytes(), manifest_bytes)
        audit = json.loads((out / "data_audit.json").read_text())
        self.assertEqual(audit["manifest_sha256"], hashlib.sha256(manifest_bytes).hexdigest())
        run = json.loads((out / "execution.json").read_text())
        self.assertEqual(run["status"], "audit_passed_no_inference")
        self.assertFalse(run["model_forward_executed"])
        self.assertFalse(run["inference_complete"])
        self.assertEqual(run["training_steps"], 0)
        for name, digest in run["code_sha256"].items():
            source_path = Path(__file__).resolve().parents[1] / name
            self.assertEqual(digest, hashlib.sha256(source_path.read_bytes()).hexdigest())
        self.assertFalse((out / "query_results.csv").exists())


if __name__ == "__main__":
    unittest.main()
