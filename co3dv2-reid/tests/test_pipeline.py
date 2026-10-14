import csv
import importlib.util
import io
import json
from pathlib import Path
from unittest.mock import patch
import tempfile
import os
import subprocess
import sys
import unittest
import zlib

import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location("pipeline", Path(__file__).parents[1] / "cli.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
CONFIG = p.read_json(p.HERE / "config.json")


def frame(i, hidden=False):
    angle = i / 100 * 2 * np.pi
    return {"sequence_name": "s", "frame_number": i * 3, "frame_timestamp": i / 2,
            "image": {"path": f"suitcase/s/images/frame{i}.jpg", "size": [400, 600]},
            "mask": {"path": f"suitcase/s/masks/frame{i}.png"}, "camera_name": None,
            "meta": {"frame_type": "test_unseen" if hidden else "train_known"},
            "viewpoint": {"R": np.eye(3).tolist(), "T": [np.cos(angle), np.sin(angle), 0]}}


def rows(n=12):
    return [{**dict.fromkeys(p.REVIEW_FIELDS, ""), "sequence_name": f"s{i}", "status": "accept",
             "travel_suitcase": "pass", "quality": "pass", "view_diversity": "pass", "mask_quality": "pass",
             "physical_group": f"g{i}", "identity_evidence": "synthetic fixture", "reason": "fixture",
             "reviewer": "test fixture, not real data", "reviewed_at": "2026-10-14"} for i in range(n)]


class PipelineTests(unittest.TestCase):
    def test_configuration_budgets_and_ratios(self):
        p.validate_config(CONFIG)
        for changes in ({"release": "other"}, {"split_ratios": [0.4, 0.4, 0.4]},
                        {"transfer_limit_bytes": 2 * 1024 ** 3}, {"pilot_sequences": 50},
                        {"query_frames": 7}, {"attempts": 99}):
            with self.assertRaises(ValueError):
                p.validate_config({**CONFIG, **changes})

    def test_candidate_filter_and_unknown_metadata(self):
        ff = [frame(i) for i in range(30)] + [frame(100, True)]
        idx = {f[k]["path"]: {} for f in ff for k in ("image", "mask")}
        got = p.candidates(ff, idx, CONFIG)
        self.assertEqual(len(got["s"]), 30)
        del idx[ff[0]["mask"]["path"]]
        self.assertEqual(len(p.candidates(ff, idx, CONFIG)["s"]), 29)
        for f in ff:
            f["image"]["size"] = [128, 200]
        self.assertFalse(p.candidates(ff, idx, CONFIG))

    def test_representative_determinism_spacing_and_geometry(self):
        ff = [frame(i) for i in range(101)]
        chosen = p.representative(ff, 6, 0.05)
        self.assertEqual(chosen, p.representative(list(reversed(ff)), 6, 0.05))
        self.assertEqual(len(chosen), 6)
        for i, a in enumerate(chosen):
            for b in chosen[i + 1:]:
                self.assertGreaterEqual(abs(a["frame_timestamp"] - b["frame_timestamp"]), 2.5)
        self.assertTrue(np.allclose(p.camera_direction(frame(0)), [-1, 0, 0]))
        with self.assertRaisesRegex(ValueError, "time diversity"):
            p.representative([frame(0)] * 10, 6, 0.05)

    def test_review_csv_and_pending_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "review.csv"
            p.make_review(file, {f"s{i}" for i in range(12)})
            pending = p.load_review(file, {f"s{i}" for i in range(12)})
            with self.assertRaisesRegex(ValueError, "pending"):
                p.build_splits(pending, CONFIG)
            with file.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=p.REVIEW_FIELDS); w.writeheader(); w.writerows(rows())
            reviewed = p.load_review(file, {f"s{i}" for i in range(12)})
            self.assertEqual(p.build_splits(reviewed, CONFIG), p.build_splits(list(reversed(reviewed)), CONFIG))
            bad = rows(); bad[0]["identity_evidence"] = ""
            with file.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=p.REVIEW_FIELDS); w.writeheader(); w.writerows(bad)
            with self.assertRaisesRegex(ValueError, "identity evidence"):
                p.load_review(file, {f"s{i}" for i in range(12)})

    def test_split_counts_unknown_and_duplicate_gate(self):
        splits = p.build_splits(rows(), CONFIG)
        self.assertEqual([sum(v["split"] == s for v in splits.values()) for s in ("train", "validation", "test")], [5, 4, 3])
        self.assertEqual(sum(v["unknown"] for v in splits.values()), 2)
        bad = rows(); bad[0]["duplicate_group"] = bad[1]["duplicate_group"] = "suspected"
        with self.assertRaisesRegex(ValueError, "unresolved"):
            p.build_splits(bad, CONFIG)
        with self.assertRaisesRegex(ValueError, "at least 10"):
            p.build_splits(rows(9), CONFIG)

    def write_image(self, root, name, image, fmt):
        buffer = io.BytesIO(); image.save(buffer, format=fmt); data = buffer.getvalue()
        file = root / name; file.parent.mkdir(parents=True, exist_ok=True); file.write_bytes(data)
        p.save_json(str(file) + ".verified.json", {"size": len(data), "crc32": zlib.crc32(data), "sha256": p.digest(data), "archive": "fixture.zip"})

    def test_decode_mask_quality_contact_and_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); f = frame(1)
            record = p.frame_record(f, {f[k]["path"]: {"archive": "fixture.zip"} for k in ("image", "mask")})
            rgb = Image.new("RGB", (600, 400), "blue")
            mask = Image.new("L", (600, 400), 0); mask.paste(255, (50, 50, 550, 350))
            self.write_image(root, record["image"], rgb, "JPEG"); self.write_image(root, record["mask"], mask, "PNG")
            p.contact_sheets(root, [record]); self.assertTrue((root / "contact-sheets/overview.jpg").exists())
            self.assertEqual(p.verify_records(root, [record])["pairs"], 1)
            with self.assertRaisesRegex(ValueError, "duplicate frame"):
                p.verify_records(root, [record, record])
            (root / record["image"]).write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "integrity"):
                p.validate_file(root, record["image"])
            self.write_image(root, record["image"], rgb, "JPEG")
            self.write_image(root, record["mask"], Image.new("L", (600, 400)), "PNG")
            with self.assertRaisesRegex(ValueError, "empty mask"):
                p.pair_quality(root, record)
            self.write_image(root, record["mask"], Image.new("L", (300, 200), 255), "PNG")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                p.pair_quality(root, record)
            self.write_image(root, record["mask"], mask, "PNG")
            self.write_image(root, record["image"], Image.new("RGB", (600, 400), "black"), "PNG")
            with self.assertRaisesRegex(ValueError, "placeholder"):
                p.pair_quality(root, record)
            file = root / record["image"]; file.write_bytes(b"not an image")
            p.save_json(str(file) + ".verified.json", {"size": 12, "crc32": zlib.crc32(b"not an image"), "sha256": p.digest(b"not an image")})
            with self.assertRaises(OSError):
                p.validate_file(root, record["image"])

    def test_safe_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("../outside", "/absolute", "a\\b", "C:/drive"):
                with self.assertRaises(ValueError):
                    p.safe_path(root, name)

    def test_snapshot_no_media_and_export_hash_check(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); root = base / "data"; root.mkdir()
            (root / "media.jpg").write_bytes(b"not for Git")
            p.save_json(root / "environment.json", {"data_root": str(root)})
            dest = base / "report"
            p.command(Namespace(command="snapshot", data_root=root, config=p.HERE / "config.json", destination=dest))
            self.assertFalse((dest / "media.jpg").exists())
            self.assertEqual(p.read_json(dest / "environment.json")["data_root"], "<external-data-root>")
            self.assertTrue((dest / "run-config.json").exists())
            restored = base / "restored"
            p.command(Namespace(command="export", data_root=root, config=p.HERE / "config.json", destination=restored))
            self.assertEqual((restored / "media.jpg").read_bytes(), b"not for Git")
            inventory = p.read_json(restored / "restore-inventory.json")
            for name, expected in inventory.items():
                self.assertEqual(p.digest((restored / name).read_bytes()), expected)
            with self.assertRaisesRegex(ValueError, "new and outside"):
                p.command(Namespace(command="export", data_root=root, config=p.HERE / "config.json", destination=restored))

    def test_cli_lock_and_stale_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock = root / "cli.lock"
            p.save_json(lock, {"pid": os.getpid()})
            prefix = [sys.executable, str(p.HERE / "cli.py"), "--data-root", str(root)]
            result = subprocess.run(prefix + ["verify"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertTrue(lock.exists())
            result = subprocess.run(prefix + ["recover-lock", "--lock-file", "cli.lock", "--confirm-stale"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertTrue(lock.exists())
            p.save_json(lock, {"pid": 123456789})
            result = subprocess.run(prefix + ["recover-lock", "--lock-file", "cli.lock", "--confirm-stale"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(lock.exists())

    def test_final_manifest_gallery_query_and_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits = {"known": {"split": "train", "unknown": False, "sequences": ["known_seq"]},
                      "unknown": {"split": "test", "unknown": True, "sequences": ["unknown_seq"]}}
            records = []
            for group, count in (("known", 13), ("unknown", 10)):
                for i in range(count):
                    image = f"suitcase/{group}/images/{i}.jpg"
                    mask = f"suitcase/{group}/masks/{i}.png"
                    self.write_image(root, image, Image.new("RGB", (120, 80), (i * 15 + 5, 20 if group == "known" else 100, 90)), "PNG")
                    self.write_image(root, mask, Image.new("L", (120, 80), 255), "PNG")
                    records.append({"sequence_name": group + "_seq", "image": image, "mask": mask,
                                    "size_hw": [80, 120], "frame_number": i, "timestamp": i,
                                    "frame_type": "train_known", "physical_group": group,
                                    "split": splits[group]["split"], "unknown": group == "unknown",
                                    "role": "gallery" if group == "known" and i < 3 else "query",
                                    "review_status": "accept", "identity_confirmed": True})
            self.assertEqual(p.verify_records(root, records, splits)["split_leakage"], "passed")
            bad = [dict(r) for r in records]; bad[0]["split"] = "test"
            with self.assertRaisesRegex(ValueError, "leakage"):
                p.verify_records(root, bad, splits)
            bad = [dict(r) for r in records]; bad[-1]["role"] = "gallery"
            with self.assertRaisesRegex(ValueError, "unknown group"):
                p.verify_records(root, bad, splits)
            bad = [dict(r) for r in records]; bad[0]["identity_confirmed"] = False
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                p.verify_records(root, bad, splits)
            bad = [dict(r) for r in records]; bad[0]["files"] = {"image": {"sha256": "tampered"}}
            with self.assertRaisesRegex(ValueError, "hashes/checkpoints"):
                p.verify_records(root, bad, splits)
            for r in records:
                r["duplicate_group"] = "suspected"
            with self.assertRaisesRegex(ValueError, "duplicate group"):
                p.verify_records(root, records, splits)

    def test_cli_synthetic_workflow_and_manifest_reproducibility(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); rr = rows()
            p.save_json(root / "review.json", {"source_sha256": "synthetic-review", "rows": rr})
            grouped, idx = {}, {}
            for r in rr:
                seq = r["sequence_name"]
                grouped[seq] = []
                for i in range(101):
                    f = frame(i); f["sequence_name"] = seq
                    for k in ("image", "mask"):
                        f[k]["path"] = f[k]["path"].replace('/s/', f'/{seq}/')
                        idx[f[k]["path"]] = {"archive": "fixture.zip"}
                    grouped[seq].append(f)
            base = {"data_root": root, "config": p.HERE / "config.json", "frames_reviewed": True, "stop_after": None}
            with patch.object(p, "indexes", return_value=idx), patch.object(p, "metadata", return_value=[]), patch.object(p, "candidates", return_value=grouped):
                p.command(Namespace(command="select", **base))
            selected = p.read_json(root / "selected.json")
            for n, r in enumerate(selected):
                self.write_image(root, r["image"], Image.new("RGB", (600, 400), (n % 250, n // 250 + 15, 130)), "PNG")
                self.write_image(root, r["mask"], Image.new("L", (600, 400), 255), "PNG")
            p.command(Namespace(command="split", **base))
            first = (root / "manifest.jsonl").read_bytes(), (root / "splits.json").read_bytes()
            p.command(Namespace(command="split", **base))
            self.assertEqual(first, ((root / "manifest.jsonl").read_bytes(), (root / "splits.json").read_bytes()))
            p.command(Namespace(command="verify", **base))
            self.assertEqual(p.read_json(root / "verification.json")["pairs"], 150)
            with self.assertRaisesRegex(ValueError, "selected-frame review"):
                p.command(Namespace(command="split", **{**base, "frames_reviewed": False}))


if __name__ == "__main__":
    unittest.main()
