import hashlib
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

SPEC = importlib.util.spec_from_file_location("recover_project", Path(__file__).parents[1] / "recover_project.py")
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


class RecoveryIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / "originals"
        self.stage = self.root / "stage"
        self.stage.mkdir()
        self.plan = self.root / "plan.json"

    def tearDown(self):
        self.temporary.cleanup()

    def entry(self, relative="C01/session01/image.jpg", drive_id="drive-one", payload=b"exact-original-bytes\x00\xff"):
        source = self.stage / drive_id
        source.write_bytes(payload)
        return {"relative_path": relative, "workspace_path": str(source), "drive_id": drive_id,
                "size": len(payload), "md5Checksum": hashlib.md5(payload, usedforsecurity=False).hexdigest(),
                "sha256": hashlib.sha256(payload).hexdigest()}

    def write_plan(self, entries):
        self.plan.write_text(json.dumps({"entries": entries}))

    def test_restore_preserves_bytes_and_resume_reverifies(self):
        entry = self.entry()
        self.write_plan([entry])
        first = recovery.restore(self.plan, self.data, 1, 1)
        before = (self.data / entry["relative_path"]).read_bytes()
        resumed = recovery.restore(self.plan, self.data, 1, 1)
        self.assertEqual(before, Path(entry["workspace_path"]).read_bytes())
        self.assertEqual(first["copied"], 1)
        self.assertEqual(resumed["copied"], 0)
        self.assertEqual(resumed["resumed_verified"], 1)
        self.assertFalse(first["historical_phase1_byte_identity_verified"])
        self.assertFalse(first["image_decoding_performed"])
        self.assertEqual((self.data / entry["relative_path"]).stat().st_mode & 0o777, 0o444)

    def test_existing_corrupt_destination_is_never_overwritten(self):
        entry = self.entry()
        self.write_plan([entry])
        target = self.data / entry["relative_path"]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"existing-experiment")
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 1)
        self.assertEqual(target.read_bytes(), b"existing-experiment")

    def test_staging_byte_mismatch_does_not_publish_file(self):
        entry = self.entry()
        self.write_plan([entry])
        Path(entry["workspace_path"]).write_bytes(b"corrupted-download")
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 1)
        self.assertFalse((self.data / entry["relative_path"]).exists())

    def test_duplicate_casefolded_target_rejected_before_copy(self):
        a = self.entry()
        b = self.entry("c01/SESSION01/IMAGE.JPG", "drive-two")
        self.write_plan([a, b])
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 2)
        self.assertFalse(self.data.exists())

    def test_duplicate_drive_id_is_not_counted_as_two_originals(self):
        a = self.entry()
        b = dict(a, relative_path="C02/session01/copy.jpg")
        self.write_plan([a, b])
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 2)

    def test_path_traversal_is_rejected(self):
        entry = self.entry("../escape.jpg")
        self.write_plan([entry])
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 1)
        self.assertFalse((self.root / "escape.jpg").exists())

    def test_target_directory_symlink_is_rejected(self):
        entry = self.entry()
        self.write_plan([entry])
        outside = self.root / "outside"
        outside.mkdir()
        self.data.mkdir()
        (self.data / "C01").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 1)
        self.assertEqual(list(outside.iterdir()), [])

    def test_staged_symlink_cannot_copy_unrelated_bytes(self):
        entry = self.entry()
        source = Path(entry["workspace_path"])
        original = self.root / "unrelated"
        original.write_bytes(source.read_bytes())
        source.unlink()
        source.symlink_to(original)
        self.write_plan([entry])
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 1)

    def test_file_directory_prefix_collision_rejected_before_copy(self):
        self.write_plan([self.entry("C01/a.jpg"), self.entry("C01/a.jpg/b.jpg", "drive-two")])
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 2)
        self.assertFalse(self.data.exists())

    def test_unplanned_files_do_not_pass_inventory(self):
        entry = self.entry()
        self.write_plan([entry])
        recovery.restore(self.plan, self.data, 1)
        (self.data / "C01/session01/extra.jpg").write_bytes(b"extra")
        with self.assertRaises(recovery.RecoveryError):
            recovery.inventory(self.data, [entry], 2)

    def test_count_and_metadata_integrity_are_separate(self):
        entry = self.entry()
        self.write_plan([entry])
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 850)
        entry["md5Checksum"] = "0" * 32
        self.write_plan([entry])
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 1)

    def test_local_sha_is_accepted_without_claiming_provider_integrity(self):
        entry = self.entry()
        del entry["md5Checksum"]
        entry["checksum_provenance"] = "local_download"
        self.write_plan([entry])
        result = recovery.restore(self.plan, self.data, 1)
        self.assertTrue(result["staging_plan_integrity_verified"])
        self.assertFalse(result["provider_checksums_verified"])
        self.assertEqual(result["files"][0]["checksum_provenance"], "local_download")

    def test_provenance_flag_without_provider_checksum_never_claims_verification(self):
        entry = self.entry()
        del entry["md5Checksum"]
        entry["checksum_provenance"] = "drive_metadata"
        self.write_plan([entry])
        result = recovery.restore(self.plan, self.data, 1)
        self.assertFalse(result["provider_checksums_verified"])

    def test_provider_md5_is_actually_compared_before_verification(self):
        entry = self.entry()
        entry["checksum_provenance"] = "drive_metadata"
        self.write_plan([entry])
        result = recovery.restore(self.plan, self.data, 1)
        self.assertTrue(result["provider_checksums_verified"])

    def test_no_checksum_does_not_pass_on_size_alone(self):
        entry = self.entry()
        del entry["md5Checksum"]
        del entry["sha256"]
        self.write_plan([entry])
        with self.assertRaises(recovery.RecoveryError):
            recovery.restore(self.plan, self.data, 1)

    def downloads(self, entries):
        path = self.root / "downloads.json"
        rows = [{**entry, "original_name": "original.jpg", "downloaded_bytes": entry["size"],
                 "metadata": {"id": entry["drive_id"], "title": "original.jpg", "size": str(entry["size"])}}
                for entry in entries]
        path.write_text(json.dumps({"files": rows}))
        return path, rows

    def test_prepare_plan_authenticates_manifest_and_uses_its_exact_aliases(self):
        a = self.entry("C01/session01/original.jpg")
        b = self.entry("C01/session01/original.jpg", "drive-two")
        downloads, _ = self.downloads([a, b])
        manifest = self.root / "original-manifest.json"
        manifest.write_text(json.dumps({"files":[
            {"id":a["drive_id"],"name":"original.jpg","relative_path":"C01/session01/known-alias-one.jpg","bytes":a["size"]},
            {"id":b["drive_id"],"name":"original.jpg","relative_path":"C01/session01/known-alias-two.jpg","bytes":b["size"]}]}))
        result = recovery.prepare_plan(downloads, manifest, recovery.hashes(manifest)["sha256"])
        self.assertEqual([r["relative_path"] for r in result["entries"]],
                         ["C01/session01/known-alias-one.jpg", "C01/session01/known-alias-two.jpg"])
        self.assertTrue(result["original_naming_and_id_size_mapping_authenticated"])
        self.assertFalse(result["provider_checksums_verified"])
        self.assertFalse(result["historical_phase1_byte_identity_verified"])
        self.assertEqual(result["entries"][0]["sha256"], a["sha256"])

    def test_prepare_plan_never_invents_collision_aliases(self):
        downloads, _ = self.downloads([self.entry(), self.entry(drive_id="drive-two")])
        with self.assertRaises(recovery.RecoveryError):
            recovery.prepare_plan(downloads)

    def test_prepare_plan_rejects_tampered_original_manifest(self):
        downloads, _ = self.downloads([self.entry()])
        manifest = self.root / "manifest.json"
        manifest.write_text('{"files":[]}')
        with self.assertRaises(recovery.RecoveryError):
            recovery.prepare_plan(downloads, manifest)

    def test_prepare_plan_rejects_metadata_id_mismatch(self):
        downloads, rows = self.downloads([self.entry()])
        rows[0]["metadata"]["id"] = "different-id"
        downloads.write_text(json.dumps({"files": rows}))
        with self.assertRaises(recovery.RecoveryError):
            recovery.prepare_plan(downloads)

    def old_inventory(self, entries):
        path = self.root / "historical-inventory.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["relative_path", "bytes", "sha256"])
            writer.writeheader()
            writer.writerows({"relative_path":entry["relative_path"], "bytes":entry["size"], "sha256":entry["sha256"]}
                             for entry in entries)
        return path

    def test_historical_csv_pin_authenticates_exact_current_original_bytes(self):
        entries = [self.entry(), self.entry("C02/session01/other.jpg", "drive-two", b"other-original")]
        self.write_plan(entries)
        old = self.old_inventory(entries)
        pin = recovery.hashes(old)["sha256"]
        result = recovery.restore(self.plan, self.data, 2, 2, historical_inventory=old,
                                  historical_inventory_sha256=pin)
        self.assertTrue(result["historical_phase1_byte_identity_verified"])
        self.assertEqual(result["historical_inventory_sha256"], pin)
        self.assertEqual(result["historical_source_files_verified"], 2)
        self.assertEqual(result["historical_verification_scope"], "exact_path_membership_size_and_raw_sha256_all_files")
        self.assertFalse(result["provider_checksums_verified"])

    def test_tampered_historical_csv_cannot_assert_original_byte_identity(self):
        entry = self.entry()
        self.write_plan([entry])
        recovery.restore(self.plan, self.data, 1)
        old = self.old_inventory([entry])
        pin = recovery.hashes(old)["sha256"]
        old.write_text(old.read_text() + "\n")
        with self.assertRaisesRegex(recovery.RecoveryError, "CSV SHA-256 mismatch"):
            recovery.inventory(self.data, expected_count=1, historical_inventory=old, historical_inventory_sha256=pin)

    def test_historical_membership_must_match_all_current_files(self):
        a, b = self.entry(), self.entry("C02/session01/other.jpg", "drive-two")
        self.write_plan([a,b])
        recovery.restore(self.plan, self.data, 2)
        old = self.old_inventory([a])
        with self.assertRaisesRegex(recovery.RecoveryError, "membership"):
            recovery.inventory(self.data, expected_count=2, historical_inventory=old,
                               historical_inventory_sha256=recovery.hashes(old)["sha256"])

    def test_size_equal_but_changed_raw_bytes_fail_historical_sha(self):
        entry = self.entry()
        self.write_plan([entry])
        recovery.restore(self.plan, self.data, 1)
        old = self.old_inventory([entry])
        target = self.data / entry["relative_path"]
        target.chmod(0o600)
        target.write_bytes(b"X" * entry["size"])
        with self.assertRaisesRegex(recovery.RecoveryError, "byte/size mismatch"):
            recovery.inventory(self.data, expected_count=1, historical_inventory=old,
                               historical_inventory_sha256=recovery.hashes(old)["sha256"])

    def test_historical_duplicate_membership_is_rejected(self):
        entry = self.entry()
        self.write_plan([entry])
        recovery.restore(self.plan, self.data, 1)
        old = self.old_inventory([entry,entry])
        with self.assertRaisesRegex(recovery.RecoveryError, "duplicate"):
            recovery.inventory(self.data, expected_count=1, historical_inventory=old,
                               historical_inventory_sha256=recovery.hashes(old)["sha256"])

    def test_duplicate_json_keys_are_rejected(self):
        self.plan.write_text('{"entries": [], "entries": [1]}')
        with self.assertRaises(recovery.RecoveryError):
            recovery.load_plan(self.plan)

    def test_phase2_missing_evidence_blocks_baseline(self):
        result = recovery.verify_phase2(self.root / "absent", self.data, self.root / "code")
        self.assertFalse(result["phase3_ready"])
        self.assertEqual(len(result["blockers"]), 3)
        self.assertFalse(result["test_evaluated"])

    def test_changed_protocol_never_imports_or_runs_model_code(self):
        phase2, code = self.root / "phase2", self.root / "code"
        phase2.mkdir()
        code.mkdir()
        for name in recovery.PINNED_PHASE2:
            (phase2 / name).write_text("reconstructed-from-counts")
        marker = self.root / "executed"
        (code / "baseline_data.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
        result = recovery.verify_phase2(phase2, self.data, code)
        self.assertFalse(result["phase3_ready"])
        self.assertFalse(marker.exists())

    def test_checkpoint_excludes_secrets_raw_and_model_and_verifies_payload(self):
        repo, metadata = self.root / "repo", self.root / "metadata"
        repo.mkdir()
        metadata.mkdir()
        files = {"main.py": b"code", ".env": b"private", "credentials.json": b"private",
                 "image.jpg": b"raw", "model.safetensors": b"model",
                 "outputs/video_baseline/ranking_results.csv": b"old-results",
                 "outputs/video_baseline/similarity_histogram.png": b"old-plot"}
        for name, raw in files.items():
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        (metadata / "source-inventory.json").write_text('{"verified": true}')
        archive = self.root / "checkpoint.zip"
        result = recovery.backup(repo, [metadata], archive)
        self.assertFalse(result["external_backup_verified"])
        with zipfile.ZipFile(archive) as source:
            self.assertIsNone(source.testzip())
            names = source.namelist()
            self.assertIn("repository/main.py", names)
            self.assertIn("repository/outputs/video_baseline/similarity_histogram.png", names)
            for excluded in (".env", "credentials.json", "image.jpg", "model.safetensors"):
                self.assertNotIn("repository/" + excluded, names)
            manifest = json.loads(source.read("BACKUP_MANIFEST.json"))
            for entry in manifest["members"]:
                self.assertEqual(hashlib.sha256(source.read(entry["path"])).hexdigest(), entry["sha256"])
        self.assertEqual(recovery.hashes(archive)["sha256"], result["sha256"])

    def test_checkpoint_existing_archive_cannot_be_overwritten(self):
        repo = self.root / "repo"
        repo.mkdir()
        (repo / "main.py").write_bytes(b"source")
        archive = self.root / "checkpoint.zip"
        archive.write_bytes(b"existing-backup")
        with self.assertRaises(recovery.RecoveryError):
            recovery.backup(repo, [], archive)
        self.assertEqual(archive.read_bytes(), b"existing-backup")

    def test_checkpoint_preserves_contract_arrays_but_excludes_feature_caches(self):
        repo, phase2 = self.root / "repo", self.root / "phase2"
        repo.mkdir()
        phase2.mkdir()
        (repo / "main.py").write_text("code")
        relations = phase2 / "train_relations.npz"
        essential_index = phase2 / "canonical_index.npy"
        relations.write_bytes(b"required-relations")
        essential_index.write_bytes(b"required-index")
        (phase2 / "cls-cache.npy").write_bytes(b"embeddings")
        (phase2 / "training_contract.json").write_text(json.dumps({"files":{
            "train_relations.npz":recovery.hashes(relations)["sha256"],
            "canonical_index.npy":recovery.hashes(essential_index)["sha256"]}}))
        archive = self.root / "with-relations.zip"
        recovery.backup(repo, [phase2], archive)
        with zipfile.ZipFile(archive) as source:
            self.assertIn("external/01_phase2/train_relations.npz",source.namelist())
            self.assertIn("external/01_phase2/canonical_index.npy",source.namelist())
            self.assertNotIn("external/01_phase2/cls-cache.npy",source.namelist())

    def test_checkpoint_rejects_a_changed_contract_metadata_array(self):
        repo = self.root / "repo"
        repo.mkdir()
        (repo / "train_relations.npz").write_bytes(b"changed-relations")
        (repo / "training_contract.json").write_text(json.dumps({"files":{"train_relations.npz":"0"*64}}))
        with self.assertRaises(recovery.RecoveryError):
            recovery.backup(repo, [], self.root / "bad-array.zip")


if __name__ == "__main__":
    unittest.main()
