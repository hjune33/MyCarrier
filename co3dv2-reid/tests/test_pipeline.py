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
from PIL import Image, ImageFilter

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
             "reviewer": "test fixture, not real data", "reviewed_at": "2026-10-14", "identity_status": "reviewed"} for i in range(n)]


class PipelineTests(unittest.TestCase):
    def test_configuration_budgets_and_ratios(self):
        p.validate_config(CONFIG)
        for changes in ({"release": "other"}, {"split_ratios": [0.4, 0.4, 0.4]},
                        {"transfer_limit_bytes": 2 * 1024 ** 3}, {"pilot_sequences": 50},
                        {"query_frames": 7}, {"attempts": 99}):
            with self.assertRaises(ValueError):
                p.validate_config({**CONFIG, **changes})
        for excluded in (["s", "s"], ["../s"], "s"):
            with self.assertRaises(ValueError):
                p.validate_config({**CONFIG, "excluded_sequences": excluded})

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

    def test_partial_acceptance_and_legacy_csv_do_not_confirm_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "review.csv"
            partial = rows()
            for r in partial:
                r.update(mask_quality="pending", quality="pending", identity_status="pending", physical_group="")
            with file.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=p.REVIEW_FIELDS); w.writeheader(); w.writerows(partial)
            got = p.load_review(file, {f"s{i}" for i in range(12)})
            self.assertEqual(p.review_summary(got)["accept"], 12)
            self.assertEqual(p.review_summary(got)["ready_physical_groups"], 0)
            with self.assertRaisesRegex(ValueError, "acceptance alone"):
                p.build_splits(got, CONFIG)
            with file.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=p.LEGACY_REVIEW_FIELDS); w.writeheader()
                w.writerows([{k: r[k] for k in p.LEGACY_REVIEW_FIELDS} for r in rows()])
            legacy = p.load_review(file, {f"s{i}" for i in range(12)})
            self.assertTrue(all(r["identity_status"] == "pending" for r in legacy))
            self.assertEqual(p.review_summary(legacy)["ready_physical_groups"], 0)

    def test_bom_proposal_acceptance_with_unknown_views_and_candidate_guard(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); proposed = rows()
            for r in proposed:
                r.update(view_diversity="", quality="", identity_status="pending", physical_group="")
            file = root / "proposal.csv"
            with file.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=p.REVIEW_FIELDS); w.writeheader(); w.writerows(proposed)
            p.save_json(root / "candidate-summary.json", {"selected_sequences": [r["sequence_name"] for r in proposed]})
            parsed = p.load_review(file, {r["sequence_name"] for r in proposed})
            self.assertEqual(p.review_summary(parsed)["accept"], 12)
            self.assertEqual(p.review_summary(parsed)["ready_physical_groups"], 0)
            args = Namespace(command="review-import", data_root=root, config=p.HERE / "config.json",
                             review_csv=file, include_batch=[], candidate_only=True)
            p.command(args)
            proposed[0]["hard_negative_with"] = "s1"
            with file.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=p.REVIEW_FIELDS); w.writeheader(); w.writerows(proposed)
            with self.assertRaisesRegex(ValueError, "candidate-only"):
                p.command(args)

    def test_quality_proxy_and_ranking_are_proposals_only(self):
        board = ((np.indices((128, 128)).sum(axis=0) // 6) % 2 * 100 + 70).astype('uint8')
        sharp = Image.fromarray(np.repeat(board[..., None], 3, axis=2), 'RGB')
        blurred = sharp.filter(ImageFilter.GaussianBlur(3))
        mask = Image.new("L", sharp.size, 255)
        a, b = p.quality_proxy(sharp, mask, []), p.quality_proxy(blurred, mask, [])
        self.assertGreater(a["foreground_laplacian_variance"], b["foreground_laplacian_variance"])
        self.assertFalse(a["identity_confirmed"])
        self.assertEqual(a["manual_quality"], "pending")
        with self.assertRaises(ValueError):
            p.quality_proxy(sharp, Image.new('L', sharp.size, 0), [])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); records = []
            for i, image in enumerate((sharp, blurred)):
                f = frame(i); f["image"]["size"] = [128, 128]
                record = p.frame_record(f, {f[k]["path"]: {"archive": "fixture.zip"} for k in ('image', 'mask')}, 'quality_search')
                self.write_image(root, record["image"], image, 'PNG')
                self.write_image(root, record["mask"], mask, 'PNG')
                records.append(record)
            best, ranking = p.rank_quality_frames(root, records, 1, {'s': 10}, .05)
            self.assertEqual(best[0]['frame_number'], 0)
            self.assertEqual((best, ranking), p.rank_quality_frames(root, records, 1, {'s': 10}, .05))
            self.assertEqual(ranking['quality_decisions'], 'not_assigned')
            self.assertEqual(ranking['identity_decisions'], 'not_assigned')

    def test_quality_search_reuses_pool_and_preserves_review(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p.save_json(root / 'review.json', {'rows': [{'sequence_name': 's', 'status': 'pending'}]})
            csv_file = root / 'review.csv'; csv_file.write_text('untouched review evidence\n')
            original_csv = csv_file.read_bytes()
            ff = [frame(i) for i in range(101)]
            idx = {f[k]['path']: {'archive': 'fixture.zip'} for f in ff for k in ('image', 'mask')}
            def fake_download(root, config, records):
                for r in records:
                    if not (root / r['image']).exists():
                        self.write_image(root, r['image'], Image.new('RGB', (600, 400), (r['frame_number'] % 250, 90, 130)), 'PNG')
                        mask = Image.new('L', (600, 400), 0); mask.paste(255, (80, 50, 520, 350))
                        self.write_image(root, r['mask'], mask, 'PNG')
            args = Namespace(command='quality-search', data_root=root, config=p.HERE / 'config.json', sequences=['s'], pool_frames=12)
            with patch.object(p, 'indexes', return_value=idx), patch.object(p, 'metadata', return_value=ff), patch.object(p, 'candidates', return_value={'s': ff}), patch.object(p, 'download_records', side_effect=fake_download):
                p.command(args)
                first = (root / 'quality-search/selection.json').read_bytes()
                pool = (root / 'quality-search/pool-selection.json').read_bytes()
                p.command(args)
            self.assertEqual(first, (root / 'quality-search/selection.json').read_bytes())
            self.assertEqual(pool, (root / 'quality-search/pool-selection.json').read_bytes())
            self.assertEqual(original_csv, csv_file.read_bytes())
            chosen = p.read_json(root / 'quality-search/selection.json')
            self.assertTrue(all(r['identity_status']=='pending' and not r['identity_confirmed'] and r['split'] is None for r in chosen))
            self.assertFalse((root / 'manifest.jsonl').exists())

    def test_only_ready_candidates_enter_split(self):
        reviewed = rows(13)
        reviewed[-1].update(mask_quality="pending", identity_status="pending", physical_group="")
        splits = p.build_splits(reviewed, CONFIG)
        self.assertEqual(len(splits), 12)
        self.assertNotIn("s12", [s for v in splits.values() for s in v["sequences"]])
        reviewed[-1]["status"] = "pending"
        self.assertEqual(len(p.build_splits(reviewed, CONFIG)), 12)

    def test_pending_identity_cannot_hide_duplicate_connections(self):
        reviewed = rows(14)
        reviewed[0]["duplicate_group"] = "suspicion_a"
        reviewed[1]["duplicate_group"] = "suspicion_b"
        for r, link in zip(reviewed[12:], ("suspicion_a", "suspicion_b")):
            r.update(status="pending", identity_status="pending", physical_group="uncertain_link", duplicate_group=link)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            p.build_splits(reviewed, CONFIG)

    def test_multibatch_review_import_combines_ready_groups(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); root, previous = base / "new", base / "previous"
            rr = rows()
            for target, review_rows in ((root, rr[6:]), (previous, rr[:6])):
                target.mkdir()
                p.save_json(target / "run-config.json", CONFIG)
                p.save_json(target / "candidate-summary.json", {"selected_sequences": [r["sequence_name"] for r in review_rows]})
                with (target / "review.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=p.REVIEW_FIELDS); w.writeheader(); w.writerows(review_rows)
            args = Namespace(command="review-import", data_root=root, config=p.HERE / "config.json",
                             review_csv=root / "review.csv", include_batch=[previous])
            p.command(args)
            merged = p.read_json(root / "review.json")
            self.assertEqual(p.review_summary(merged["rows"])["ready_physical_groups"], 12)
            self.assertEqual(len(p.build_splits(merged["rows"], CONFIG)), 12)
            first = (root / "review.json").read_bytes(); p.command(args)
            self.assertEqual(first, (root / "review.json").read_bytes())
            p.save_json(previous / "candidate-summary.json", {"selected_sequences": [rr[6]["sequence_name"]]})
            with self.assertRaisesRegex(ValueError, "duplicate sequence"):
                p.command(args)

    def test_excluded_sequences_and_alternative_frames_are_reproducible(self):
        ff = [frame(i) for i in range(101)]
        grouped = {f"s{i}": ff for i in range(13)}
        for seq, frames in list(grouped.items()):
            grouped[seq] = [{**f, "sequence_name": seq,
                             "image": {**f["image"], "path": f["image"]["path"].replace('/s/', f'/{seq}/')},
                             "mask": {**f["mask"], "path": f["mask"]["path"].replace('/s/', f'/{seq}/')}} for f in frames]
        idx = {f[k]["path"]: {"archive": "fixture.zip"} for frames in grouped.values() for f in frames for k in ("image", "mask")}
        config = {**CONFIG, "pilot_sequences": 10, "excluded_sequences": ["s0", "s1", "s2"]}
        result, summary = p.choose_preview(grouped, idx, config)
        self.assertEqual(len(result), 60)
        self.assertFalse(set(summary["selected_sequences"]) & {"s0", "s1", "s2"})
        self.assertEqual((result, summary), p.choose_preview(dict(reversed(list(grouped.items()))), idx, config))
        first = [{"timestamp": f["frame_timestamp"]} for f in p.representative(ff, 6, 0.05)]
        alternatives = p.alternative_frames(ff, first, 6, 0.05)
        self.assertEqual(alternatives, p.alternative_frames(ff, first, 6, 0.05))
        for f in alternatives:
            self.assertTrue(all(abs(f["frame_timestamp"] - r["timestamp"]) >= 2.5 for r in first))
        with self.assertRaises(ValueError):
            p.alternative_frames(ff, [{"timestamp": f["frame_timestamp"]} for f in ff], 6, 0.05)

    def test_cache_reuse_hash_and_lock_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); src, dst = base / "source", base / "target"
            (src / "cache").mkdir(parents=True); dst.mkdir()
            p.save_json(src / "run-config.json", CONFIG)
            for i in range(7):
                p.save_json(src / "cache" / f"suitcase_{i:03}.zip.directory.json", {"test": i})
            data = b"synthetic cache fixture"
            (src / "cache/suitcase_000.zip").write_bytes(data)
            config = {**CONFIG, "metadata_sha256": p.digest(data)}
            p.reuse_cache(dst, src, config)
            self.assertEqual((dst / "cache/suitcase_000.zip").read_bytes(), data)
            p.reuse_cache(dst, src, config)
            (src / "cli.lock").write_text("active")
            with self.assertRaisesRegex(ValueError, "active"):
                p.reuse_cache(dst, src, config)
            (src / "cli.lock").unlink()
            (src / "cache/suitcase_000.zip").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                p.reuse_cache(dst, src, config)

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
            original = (root / "quality.json").read_bytes()
            p.contact_sheets(root, [record], root / "alternatives")
            self.assertEqual(original, (root / "quality.json").read_bytes())
            self.assertTrue((root / "alternatives/contact-sheets/overview.jpg").exists())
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

    def test_cross_batch_comparison_marks_only_proposals(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp); root, previous = base / "new", base / "previous"
            for target, seq in ((root, "new_seq"), (previous, "previous_seq")):
                target.mkdir()
                p.save_json(target / "run-config.json", CONFIG)
                f = frame(1); f["sequence_name"] = seq
                for k in ("image", "mask"):
                    f[k]["path"] = f[k]["path"].replace('/s/', f'/{seq}/')
                record = p.frame_record(f, {f[k]["path"]: {"archive": "fixture.zip"} for k in ("image", "mask")})
                self.write_image(target, record["image"], Image.new("RGB", (600, 400), "blue"), "JPEG")
                self.write_image(target, record["mask"], Image.new("L", (600, 400), 255), "PNG")
                p.contact_sheets(target, [record])
            p.save_json(previous / "review.json", {"rows": [{"status": "accept", "sequence_name": "previous_seq"}]})
            p.command(Namespace(command="compare", data_root=root, config=p.HERE / "config.json", against_root=previous))
            result = p.read_json(root / "cross-batch-comparison.json")
            self.assertEqual(result["shared_sequence_ids"], [])
            self.assertEqual(result["exact_duplicate_pairs"], 1)
            self.assertFalse(result["proposals"][0]["identity_confirmed"])
            self.assertTrue((root / "contact-sheets/cross-batch-overview.jpg").exists())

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
                                    "review_status": "accept", "identity_confirmed": True, "identity_status": "reviewed"})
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
