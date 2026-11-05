#!/usr/bin/env python3
"""Replay recorded Phase 2 decisions into a NEW recovery candidate.

This does not restore historical output bytes or evaluate any model. Missing
unapproved AI draft prose is marked missing; no human decision is invented.
Historical pins remain evidence and are never substituted for current digests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dinov2-carrier-baseline"))
HISTORICAL = {
    "source_manifest": "32ff7097fb7f22c17d4c3558d9b5a5751f766b05ecf0c13d8ce5ab9b6d13e89e",
    "prior_visual_decisions": "a49faeeb89d6b01c1bd018c2a6bd274204b39c1d56d7a8cd9a2accad0c01cd88",
    "review_inventory": "fe9aa83af3aecfe08a5c90dfcc9f94a6993899aedcbb73158b0da4614fe56a21",
    "protocol": "51cd60d0ba57138054597724b8d54351c5e77934f96e43a4c16dfa6bfba052fd",
    "training_contract": "98fe138351303fd752d9b31ccbf142a5e6933e252c54d333036b45ffeeb77a7f",
    "proposal": "2df26fccb9708d9d91c001c20ae29a5288188657a4e3767984295ca00c9cd684",
    "split_code": "a014ca5bb742e5ab65fd18efe35195b755ed6d842655d7d9504b843df75cdaa3",
    "review_code": "9b0b1c5f5807341a3afc7792ada6d633cc2ad37c97222a35b981912596514e3a",
}
USER = "사용자(현재 대화 확인)"
DATE = "2026-11-02"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prior_decisions(source: Path, destination: Path) -> None:
    if destination.exists():
        if digest(destination) != HISTORICAL["prior_visual_decisions"]:
            raise ValueError("Existing prior decisions do not match the historical pin")
        return
    rows = []
    for relative in (
        "C05/session01/캐리어05_네이비_2사이즈_정면_01.jpg",
        "C06/session01/캐리어05_그레이_2사이즈_정면_01.jpg",
    ):
        rows.append({"relative_path": relative, "sha256": digest(source / relative),
                     "decision": "excluded", "reason": "visually_confirmed_multiple_target_suitcases",
                     "label_scope": "unknown", "reviewer": "Codex prior visual inspection",
                     "reviewed_at": DATE,
                     "evidence": "docs/head_only_dataset_audit_2026-11-02.md:70; two suitcases of different sizes in the same full frame",
                     "provenance": ""})
    destination.parent.mkdir(parents=True, exist_ok=True)
    write(destination, rows)
    if digest(destination) != HISTORICAL["prior_visual_decisions"]:
        raise ValueError("Replayed prior decisions failed the historical SHA-256 pin")


def initial_reviews(audit: Path, reviews: Path, evidence: dict) -> list[dict]:
    inventory = read(audit / "inventory.csv")
    by_path = {r["relative_path"]: r for r in inventory}
    cells = {r["relative_path"]: int(r["image_index"]) for r in read(audit / "contact_index.csv")}
    holdout_statement = "실제 캐리어는 총 5개. C09, C10은 기존 Drive에 있으며 보조 평가용으로 예약. 나머지 3개는 아직 사진이 없으므로 별도 ID로 등록하고 촬영 대기 처리. 5개 모두 Proxy 학습/검증/테스트에서 제외."
    ids = read(reviews / "id_reviews.csv")
    for row in ids:
        draft = evidence.get(row["source_label"])
        if draft is None:
            row["reason"] = "historical_unapproved_AI_draft_text_unrecoverable; no_new_identity_decision"
        else:
            if row["source_label"] in ("C170", "C171"):
                draft += " 사용자가 같은 제조사·모델이고 실사용자가 다르다고 확인했다. 출처/AI 여부 미확정으로 실제 채택은 보류."
            row["reason"] = "AI visual draft; NOT APPROVED; " + draft + " 출처 확인 불가라는 사용자 답변에 따라 실제 Proxy 채택 보류."
        row["ai_status"] = "unknown"
        if row["source_label"] == "C06":
            row.update(review_state="excluded", reviewer=USER, reviewed_at=DATE,
                       evidence="사용자 확인: 다중 대상 9장 제외. C06 모든4장에 두 크기 캐리어가 함께 보임.",
                       reason="multiple_target_suitcases_user_confirmed")
        if row["source_label"] == "C15":
            row.update(reviewer=USER, reviewed_at=DATE,
                       evidence="사용자 확인: C15 session01(test4)와 session02(test5)는 같은 물리적 캐리어. 출처/AI 여부는 확인 불가이므로 승인 보류.")
    write(reviews / "id_reviews.csv", ids)
    images = read(reviews / "image_reviews.csv")
    excluded = []
    for row in images:
        label = by_path[row["relative_path"]]["source_label"]
        if label == "C06" or (label == "C05" and cells[row["relative_path"]] <= 5):
            row.update(review_state="excluded", reviewer=USER, reviewed_at=DATE,
                       evidence="사용자 답변: 다중 대상 9장 제외, 단독 3장 후보 유지.", reason="multiple_target_suitcases_user_confirmed")
            excluded.append(row["relative_path"])
    if len(excluded) != 9:
        raise ValueError("Original nine multi-target exclusions could not be mapped")
    write(reviews / "image_reviews.csv", images)
    holdouts = read(reviews / "holdouts.csv")
    for number, row in enumerate(holdouts):
        row.update(reservation_status="reserved", capture_status="pending", reviewer=USER,
                   reviewed_at=DATE, evidence=holdout_statement)
        row.update(source_labels=("C09", "C10")[number] if number < 2 else "",
                   source_state="existing" if number < 2 else "awaiting_photos")
    write(reviews / "holdouts.csv", holdouts)
    pairs = read(reviews / "pair_reviews.csv")
    fields = list(pairs[0])

    def add_pair(left: dict, right: dict, identity: str, product: str, text: str) -> None:
        row = dict.fromkeys(fields, "")
        row.update(left_path=left["relative_path"], right_path=right["relative_path"],
                   left_sha256=left["sha256"], right_sha256=right["sha256"],
                   identity_relation=identity, product_relation=product, source_relation="unknown",
                   image_relation="unreviewed", reviewer=USER, reviewed_at=DATE, evidence=text)
        pairs.append(row)

    left = next(r for r in inventory if r["source_label"] == "C15" and r["session"] == "session01")
    right = next(r for r in inventory if r["source_label"] == "C15" and r["session"] == "session02")
    add_pair(left, right, "confirmed_same", "unknown", "사용자 확인: C15의 두 세션은 같은 물리적 캐리어. 출처 및 실사 여부 승인은 아님.")
    left = next(r for r in inventory if r["source_label"] == "C170")
    right = next(r for r in inventory if r["source_label"] == "C171")
    add_pair(left, right, "confirmed_distinct", "same", "사용자 원문: 같은제조사의 같은모델인데 실사용자가 달라. 다른 사용자의 동종 모델 실물 관계로 기록; 실사 출처 승인은 아님.")
    write(reviews / "pair_reviews.csv", pairs)
    return inventory


def apply_decisions(audit: Path, reviews: Path, recorded: dict) -> dict:
    audit_matches = {name: digest(audit / name) == expected
                     for name, expected in recorded["historical_phase1_artifact_sha256"].items()}
    # The old contact index records every source path/SHA and each cell ordinal;
    # its digest authenticates the source-bound review mapping independently of
    # timestamped audit summaries and regenerated PNGs.
    for name in ("contact_index.csv", "duplicate_candidates.csv"):
        if not audit_matches[name]:
            raise ValueError(f"Rebuilt {name} does not match its recorded historical SHA-256")
    inventory = initial_reviews(audit, reviews, recorded["visual_evidence"])
    statement = recorded["all_photos_statement"]
    for name in ("id_reviews.csv", "image_reviews.csv"):
        rows = read(reviews / name)
        for row in rows:
            if name == "image_reviews.csv" and not row["review_state"]:
                continue
            row.update(ai_status="reviewed_no_ai", provenance="reviewed_photo", reviewer=USER, reviewed_at=DATE)
            row["evidence"] = " | ".join(x for x in (row["evidence"], statement) if x)
            row["reason"] += (";user_confirmed_real_photos_no_ai;proxy_identity_approval_pending"
                              if row["review_state"] == "review_required" else ";user_confirmed_real_photos_no_ai")
        write(reviews / name, rows)
    ids = read(reviews / "id_reviews.csv")
    by_label = {r["source_label"]: r for r in ids}
    for label, expected in recorded["historical_id_membership_sha256"].items():
        if by_label[label]["membership_sha256"] != expected:
            raise ValueError(f"Restored source membership differs from the historical approved batch: {label}")
    for batch in recorded["batches"]:
        for label in batch["source_labels"]:
            row = by_label[label]
            if row["review_state"] != "review_required":
                raise ValueError("Recorded approval overlaps an earlier review")
            values = {key: value.replace("__RECOVERY_MEMBERSHIP__", row["membership_sha256"])
                      .replace("__RECOVERY_LABEL__", label) for key, value in batch["review_values"].items()}
            row.update(values)
    write(reviews / "id_reviews.csv", ids)
    # Original 12 pHash candidates retain their original ordering. Additional
    # seven pairs are mapped by the original audit contact-cell identifiers.
    originals = read(audit / "duplicate_candidates.csv")
    if len(originals) != 12:
        raise ValueError("Original pHash candidate count differs; no decisions applied by guessed order")
    pairs = read(reviews / "pair_reviews.csv")
    fields = list(pairs[0])
    cells = {(r["source_label"], int(r["image_index"])): r for r in read(audit / "contact_index.csv")}
    relations = {}
    for row, relation, expected in zip(originals, recorded["original_pair_relations"], recorded["original_pair_cells"]):
        left_label, left_cell, right_label, right_cell, distance = expected
        left, right = cells[left_label, left_cell], cells[right_label, right_cell]
        if (row["left_path"], row["right_path"]) != (left["relative_path"], right["relative_path"]):
            raise ValueError("Rebuilt pHash candidate differs from the recorded original contact-cell mapping")
        if row.get("phash_distance") != str(distance):
            raise ValueError("Rebuilt pHash candidate distance differs from the historical record")
        relations[tuple(sorted((row["left_path"], row["right_path"])))] = relation
    for label, left_cell, right_cell in recorded["additional_repeated_pairs"]:
        left, right = cells[label, left_cell], cells[label, right_cell]
        row = dict.fromkeys(fields, "")
        row.update(left_path=left["relative_path"], right_path=right["relative_path"],
                   left_sha256=left["sha256"], right_sha256=right["sha256"],
                   identity_relation="unreviewed", product_relation="unknown", source_relation="unknown", image_relation="unreviewed")
        pairs.append(row)
        relations[tuple(sorted((row["left_path"], row["right_path"])))] = "repeated"
    if len(relations) != 19 or len(pairs) != 21:
        raise ValueError("Historical pair mapping is incomplete")
    proposal_sha = HISTORICAL["proposal"]
    for row in pairs:
        key = tuple(sorted((row["left_path"], row["right_path"])))
        if key not in relations:
            continue
        relation = relations[key]
        row.update(image_relation=relation, reviewer=USER, reviewed_at=DATE,
                   evidence=f"사용자 원문: 권고안 전체 적용. 권고안 SHA {proposal_sha}. 사진 관계만 승인: " + relation + ". 반복 확정 그룹은 기존 코드의 경로 사전순 첫 사진만 대표로 사용. 의미 있는 시점/표현 차이는 유지. C98/C103 실물 관계는 별도 응답 대기.")
        if {row["left_path"].split("/")[0], row["right_path"].split("/")[0]} == {"C98", "C103"}:
            row["identity_relation"] = "confirmed_distinct"
            row["evidence"] += f" | 별도 실물 관계 답변 사용자 원문: 서로 다른 실물로 확인. C98/C103은 서로 다른 물리적 캐리어로 확인. 제품 모델/출처 유형/verified_physical 상태로 자동 승격하지 않음. 권고안 SHA {proposal_sha}."
    write(reviews / "pair_reviews.csv", pairs)
    frames = read(reviews / "frame_reviews.csv")
    if len(frames) != 22 or [r["relative_path"] for r in frames] != recorded["original_frame_paths"]:
        raise ValueError("Historical 22 primary frames could not be mapped")
    for row in frames:
        if row["frame_index"] != "0" or not row["view_pixel_sha256"]:
            raise ValueError("Unexpected frame mapping")
        row.update(frame_decision="approved", reviewer=USER, reviewed_at=DATE,
                   evidence=f"사용자 원문: 22개 모두 frame 0 승인. 권고안 SHA {proposal_sha}. RGB frame0만 대표로 사용하고 회색 보조 frame1은 추가사진으로 세지 않음. 기존 제외/예약/라벨을 유지하는 기술 프레임 승인. 원본 SHA/대표 pixel SHA에 연결.")
    write(reviews / "frame_reviews.csv", frames)
    images = read(reviews / "image_reviews.csv")
    exclusion = cells["C142", 7]["relative_path"]
    matches = [r for r in images if r["relative_path"] == exclusion]
    if len(matches) != 1 or matches[0]["review_state"]:
        raise ValueError("C142 cell7 exclusion could not be mapped")
    matches[0].update(review_state="excluded", provenance="reviewed_photo", ai_status="reviewed_no_ai", reviewer=USER, reviewed_at=DATE,
                      evidence=f"사용자 원문: 권고안 전체 적용. 권고안 SHA {proposal_sha}. C142 #7은 보관덮개가 본체 전체를 가려 모델 입력에서 제외. 원본과 나머지6장/라벨은 보존.",
                      reason="target_fully_occluded_by_storage_cover;user_approved_technical_exclusion")
    write(reviews / "image_reviews.csv", images)
    missing = [r["source_label"] for r in ids if r["review_state"] == "review_required" and r["source_label"] not in recorded["visual_evidence"]]
    return {"missing_unapproved_draft_labels": missing,
            "source_rows": len(inventory), "approved_ids": sum(r["review_state"] == "provisional_listing" for r in ids),
            "pair_rows": len(pairs), "approved_frames": len(frames),
            "historical_phase1_artifact_sha256_matched": audit_matches,
            "historical_id_membership_sha256_matched": len(recorded["historical_id_membership_sha256"]),
            "all_historical_source_sha256_authenticated": audit_matches["contact_index.csv"] or audit_matches["inventory.csv"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--prior-only", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--recorded-decisions", type=Path, default=REPO / "recovery/2026-11-05/recorded-decisions.json")
    args = parser.parse_args()
    if digest(args.source_manifest) != HISTORICAL["source_manifest"]:
        raise ValueError("Source manifest is not authenticated by its original SHA-256")
    if args.prior_only:
        prior_decisions(args.data_root, args.prior_only)
        print(json.dumps({"prior_decisions_sha256": digest(args.prior_only), "historical_pin_matched": True}))
        return 0
    if args.audit_dir is None or args.output_dir is None:
        parser.error("--audit-dir and --output-dir are required for replay")
    from review_dataset import SCHEMAS, prepare_reviews, compile_reviews
    for filename, pin in (("split_dataset.py", "split_code"), ("review_dataset.py", "review_code")):
        if digest(REPO / "dinov2-carrier-baseline" / filename) != HISTORICAL[pin]:
            raise ValueError(f"Historical decision replay requires authenticated original {filename}")
    recorded = json.loads(args.recorded_decisions.read_text())
    output = args.output_dir.resolve()
    if output.exists() or output.is_relative_to(args.data_root.resolve()) or output.is_relative_to(args.audit_dir.resolve()):
        raise ValueError("Recovery output must be new and outside source/audit")
    output.mkdir(parents=True)
    reviews, results = output / "review_inputs", output / "phase2"
    prepare_reviews(args.audit_dir, args.data_root, reviews)
    replay = apply_decisions(args.audit_dir, reviews, recorded)
    summary = compile_reviews(args.audit_dir, args.data_root, reviews, results)
    actual = {name: digest(results / (name + ".json" if name != "review_inventory" else name + ".csv"))
              for name in ("review_inventory", "protocol", "training_contract")}
    provenance = {"schema": "carrier-phase2-recovery-v1", "status": "new_reconstructed_protocol",
                  "historical_artifact_bytes_restored": {name: actual[name] == HISTORICAL[name] for name in actual},
                  "historical_pins": HISTORICAL, "current_digests": actual,
                  "reconstructed_file_sha256": {"protocol.json": actual["protocol"],
                                                 "training_contract.json": actual["training_contract"],
                                                 "review_inventory.csv": actual["review_inventory"]},
                  "source_manifest_sha256": digest(args.source_manifest),
                  "source_map_historical_sha_verified": True,
                  "human_decisions_replayed": True,
                  "no_unrecorded_human_approval": True,
                  "historical_manifest_byte_equality_verified": False,
                  "all_historical_image_sha256_available": replay["all_historical_source_sha256_authenticated"],
                  "all_historical_source_sha256_authenticated": replay["all_historical_source_sha256_authenticated"],
                  "membership_hashes_recomputed_on_restored_files": True,
                  "historical_per_id_membership_hashes_available": len(recorded["historical_id_membership_sha256"]),
                  "review_evidence_reconstruction": "Historical approval statements and label scopes are replayed. ID membership hashes are recomputed from restored files; 52 are directly compared with archived per-ID hashes. Whole-file historical contact-index SHA-256 authenticates every source path/image SHA and contact-cell ordinal. Original final review CSV bytes remain unavailable.",
                  "recorded_decisions_sha256": digest(args.recorded_decisions),
                  "current_review_inputs_sha256": {name: digest(reviews / name) for name in SCHEMAS},
                  "decision_provenance": recorded["provenance"], "replay": replay,
                  "original_proposal_json_restored": False,
                  "proposal_reference_policy": "Approval evidence cites the historical proposal SHA recorded in original commands; no replacement proposal was fabricated.",
                  "partition_proof": {"method": "Original split code and original path-bound recorded decisions replayed on authenticated source path metadata and current verified source bytes",
                                      "historical_split_manifest_byte_equality_verified": False,
                                      "scope": "Deterministic reconstruction; historical manifest bytes unavailable. Counts are corroboration, not equality proof."},
                  "rebuilt_items": ["Phase1 contact sheets and time/environment-dependent audit metadata", "review_context linked to new audit hashes", "unrecoverable unapproved AI draft prose marked missing", "versioned protocol and deterministic manifests"],
                  "test_inference_executed": False, "head_training_executed": False,
                  "summary": summary}
    write_json(output / "recovery_provenance.json", provenance)
    ledger = {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "sha256.json", ledger)
    print(json.dumps({"status": provenance["status"], "results": str(results), "digests": actual, "replay": replay, "summary": summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
