#!/usr/bin/env python3
"""Create a new, evidence-bound Proxy curation overlay; never edit source data.

The 2026-11-18 user instruction authorizes reuse of the completed visual audit
for clear folder Proxy labels. It does not verify physical identity, independent
photographic provenance, or absence of AI in every new source photograph.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
AUDIT = Path("audits/2026-11-18")
PHASE2 = Path("recovery/2026-11-05/phase2-replay-v1/phase2")
USER_CLARIFICATION_INPUT = AUDIT / "v2-finalization/curation-user-clarifications.json"
VIEW_REVIEW_INPUT = AUDIT / "v2-finalization/curation-view-review.json"
ASSIGNMENT_PLAN_INPUT = AUDIT / "v2-finalization/split-assignment-plan.csv"
INPUTS = (
    AUDIT / "media-v1/inventory.csv",
    AUDIT / "visual-a.json",
    AUDIT / "visual-b.json",
    AUDIT / "visual-new-files-combined.csv",
    AUDIT / "media-v1/perceptual_candidates.csv",
    AUDIT / "evaluation-reservation-denylist.json",
    AUDIT / "cross-id-similarity-review.json",
    PHASE2 / "split_manifest.csv",
    PHASE2 / "graph_groups.json",
    PHASE2 / "review_inputs/pair_reviews.csv",
    USER_CLARIFICATION_INPUT,
    VIEW_REVIEW_INPUT,
    ASSIGNMENT_PLAN_INPUT,
    AUDIT / "v2-finalization/curation-view-review-validation.json",
    AUDIT / "v2-finalization/curation-view-review-test.json",
)

USER_DISTINCT = (("C246", "C268"), ("C291", "C292"), ("C446", "C447"))
SOURCE_GROUPS = (
    ("confirmed-distinct-source-guard-C246-C268", ("C246", "C268")),
    ("confirmed-distinct-source-guard-C291-C292", ("C291", "C292")),
    ("shared-listing-prefix-C446-C447", ("C446", "C447")),
    ("historical-development-background-C36-C381", ("C36", "C381")),
    ("pastel-display-family", ("C62", "C421", "C422", "C430", "C431", "C432", "C433")),
    ("tumi-retail-red-mat", ("C448", "C452", "C453", "C454", "C459")),
)
FOLLOWUP_DISTINCT_GROUPS = SOURCE_GROUPS[3:]
# The later 2026-11-18 user reply resolves all three cross-ID groups.  Source
# guards stay intact: a shared background is not independent source provenance.
UNRESOLVED_GROUPS = ()
EXCLUDE_FLAGS = {
    "multi_panel_collage": "composite_multiple_views_excluded",
    "screenshot_or_letterboxed_capture": "screenshot_or_large_UI_borders_excluded",
    "embedded_borders_or_screenshot": "screenshot_or_large_UI_borders_excluded",
    "phone_screenshot": "screenshot_or_large_UI_borders_excluded",
    "phone_screenshot_and_low_light": "screenshot_or_large_UI_borders_excluded",
    "letterboxed_source_consistency_review": "screenshot_or_large_UI_borders_excluded",
}
QUARANTINE_FLAGS = {
    "category_scope_review": "target_category_scope_unresolved",
    "target_scope_confirmation": "target_category_scope_unresolved",
    "visible_multiple_luggage_background": "single_foreground_target_unresolved",
    "additional_bag_visible": "single_foreground_target_unresolved",
    "busy_retail_background_and_partial_views": "single_foreground_target_unresolved",
    "ambiguous_base_component_view": "ambiguous_component_image_only_not_confirmed_multi_object",
    "catalogue_style_source_uncertain": "catalogue_physical_photo_provenance_unresolved",
}
NOT_EVAL_FLAGS = {
    "partial_or_component_only_view", "partial_component_view", "partial_detail_view",
    "extreme_partial_view", "interior_or_detail_view", "limited_view_coverage",
    "packaging_occlusion", "low_light_and_contrast",
}
NEAR_VIEW_FLAGS = {"near_duplicate_view_candidate", "near_repeated_view_candidate"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def csv_bytes(rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def write_new_or_identical(path: Path, value: bytes):
    if path.is_symlink():
        raise ValueError("Output symlink rejected")
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError(f"Refusing to overwrite different curation evidence: {path}")
        return
    with path.open("xb") as stream:
        stream.write(value)


def validate_view_review(value: dict, by_path: dict) -> dict[str, dict]:
    """Validate explicit per-image observations, without inferring eligibility.

    Missing flags in the original contact-sheet notes did not establish a
    whole-body view. Every final evaluation photograph now needs this separate
    actual-viewed positive record; unreviewed photographs remain training-only.
    """
    if value.get("schema") != "carrier-v2-evaluation-view-review-v1":
        raise ValueError("Unsupported whole-body review schema")
    reviewed = {}
    for row in value["image_reviews"]:
        path = row["relative_path"]
        if path not in by_path or path in reviewed:
            raise ValueError("Unknown or repeated evaluation review image")
        original = by_path[path]
        if row["raw_sha256"] != original["sha256"] or row["source_label"] != original["source_label"]:
            raise ValueError("Evaluation review raw hash/label mismatch")
        if row.get("actually_viewed") is not True or type(row.get("eligible_gallery_query")) is not bool:
            raise ValueError("Evaluation review must explicitly record actual viewing and boolean eligibility")
        if not row.get("reason") or not row.get("evidence_sheet") or len(row.get("evidence_sheet_sha256", "")) != 64:
            raise ValueError("Evaluation view reason and hashed evidence are required")
        if int(original["source_label"][1:]) < 176:
            raise ValueError("Historical development cannot enter fresh evaluation review")
        reviewed[path] = row
    return reviewed


def validate_user_clarifications(value: dict, by_path: dict) -> dict:
    if value.get("schema") != "carrier-v2-user-clarifications-v1":
        raise ValueError("Unsupported user clarification schema")
    responses = {row["review_id"]: row for row in value["responses"]}
    if set(responses) != {"within-ID-C435", "C36-C381", "pastel-display-family", "tumi-retail-red-mat"}:
        raise ValueError("User clarification scope changed")
    for response in responses.values():
        if not response.get("exact_user_text") or not response.get("members"):
            raise ValueError("Missing exact user reply or hash-bound members")
        expected = {path for path, row in by_path.items() if row["source_label"] in response["source_labels"]}
        members = {row["relative_path"]: row for row in response["members"]}
        if set(members) != expected:
            raise ValueError("User confirmation membership is not bound to current source bytes")
        if any(row["raw_sha256"] != by_path[path]["sha256"] for path, row in members.items()):
            raise ValueError("User confirmation raw hash mismatch")
        if response.get("source_independence_verified") is not False:
            raise ValueError("Physical confirmation must not imply source independence")
        resolution = ("all_images_same_physical_carrier_no_white_case_or_cover" if response["review_id"] == "within-ID-C435"
                      else "all_central_carriers_pairwise_distinct")
        if response.get("physical_resolution") != resolution:
            raise ValueError("User physical clarification does not support the declared resolution")
    return responses


class UnionFind:
    def __init__(self, values):
        self.parent = {x: x for x in values}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def build(repo: Path) -> dict[str, bytes]:
    inventory = read_csv(repo / INPUTS[0])
    by_path = {x["relative_path"]: x for x in inventory}
    if len(by_path) != len(inventory) or len(inventory) != 2539:
        raise ValueError("Unexpected frozen audit membership")
    if any(x["decode_status"] != "ok" for x in inventory):
        raise ValueError("Unsuccessful decoder evidence")
    clarification_value = json.loads((repo / USER_CLARIFICATION_INPUT).read_text())
    clarifications = validate_user_clarifications(clarification_value, by_path)
    eval_review_value = json.loads((repo / VIEW_REVIEW_INPUT).read_text())
    evaluation_review = validate_view_review(eval_review_value, by_path)
    if len(evaluation_review) != 654:
        raise ValueError("Draft-002 evaluation review must account for all 654 selected photographs")
    expected_review = {row["relative_path"]: row["raw_sha256"] for row in eval_review_value["draft_evaluation_members"]}
    if expected_review != {path: row["raw_sha256"] for path, row in evaluation_review.items()}:
        raise ValueError("Whole-body review coverage differs from fixed Draft-002 evaluation membership")
    if digest((repo / ASSIGNMENT_PLAN_INPUT).read_bytes()) != eval_review_value["source_draft_dataset_sha256"]:
        raise ValueError("Whole-body review is not bound to fixed Draft-002 assignment bytes")
    plan_eval = {row["relative_path"]: row["raw_sha256"] for row in read_csv(repo / ASSIGNMENT_PLAN_INPUT)
                 if row["partition"] in {"validation", "test"}}
    if plan_eval != expected_review:
        raise ValueError("Evaluation view whitelist differs from preserved assignment plan")
    for path, expected_sha in eval_review_value["review_part_sha256"].items():
        if Path(path) not in INPUTS or digest((repo / path).read_bytes()) != expected_sha:
            raise ValueError("Whole-body review source evidence hash mismatch")
    visual = {x["relative_path"]: x for x in read_csv(repo / AUDIT / "visual-new-files-combined.csv")}
    for path, row in visual.items():
        if row["raw_sha256"] != by_path[path]["sha256"] or row["actual_viewed"].lower() != "true":
            raise ValueError("Visual audit is not bound to these actually viewed bytes")
    flags, observations, evidence = defaultdict(set), defaultdict(list), defaultdict(set)
    a = json.loads((repo / AUDIT / "visual-a.json").read_text())
    b = json.loads((repo / AUDIT / "visual-b.json").read_text())
    for row in a["image_reviews"]:
        path = row["relative_path"]
        if row["raw_sha256"] != by_path[path]["sha256"] or not row["actual_viewed"]:
            raise ValueError("Visual A byte/view mismatch")
        flags[path].update(row["flags"])
        observations[path].append(row["candidate_reason"])
        evidence[path].add(row["evidence_sheet"])
    for row in b["findings"]:
        path = row["relative_path"]
        flags[path].add(row["category"])
        observations[path].append(row["observation"])
    for path, row in visual.items():
        evidence[path].add(row["evidence_sheet"])
        if not observations[path]:
            observations[path].append(row["candidate_reason"])

    split = read_csv(repo / PHASE2 / "split_manifest.csv")
    selected = {x["relative_path"]: x for x in split if x["split"] in {"train", "validation"}}
    if len(selected) != 497 or len({x["source_label"] for x in selected.values()}) != 97:
        raise ValueError("Historical selected development membership changed")
    for path, row in selected.items():
        if row["sha256"] != by_path[path]["sha256"] or row["view_pixel_sha256"] != by_path[path]["pixel_sha256"]:
            raise ValueError("Historical raw/pixel evidence does not match")
    deny = json.loads((repo / AUDIT / "evaluation-reservation-denylist.json").read_text())
    reserved_labels = set(deny["block_source_labels"])
    if len(reserved_labels) != 26:
        raise ValueError("Reserved label membership changed")
    old_graph = json.loads((repo / PHASE2 / "graph_groups.json").read_text())
    old_pairs = read_csv(repo / PHASE2 / "review_inputs/pair_reviews.csv")
    unresolved_labels = {label for _, labels in UNRESOLVED_GROUPS for label in labels}

    # A conservative view graph, not a duplicate or physical-identity verdict.
    view = UnionFind(by_path)
    near_by_label = defaultdict(list)
    for path, fs in flags.items():
        if fs & (NEAR_VIEW_FLAGS | {"limited_view_coverage"}):
            near_by_label[by_path[path]["source_label"]].append(path)
    for paths in near_by_label.values():
        for other in paths[1:]:
            view.union(paths[0], other)
    for path, review in evaluation_review.items():
        for peer in review.get("view_group_merge_with", []):
            if peer not in by_path or by_path[path]["source_label"] != by_path[peer]["source_label"]:
                raise ValueError("Visual view merge must stay within one Proxy folder")
            view.union(path, peer)
    for pair in read_csv(repo / AUDIT / "media-v1/perceptual_candidates.csv"):
        if pair["left_id"] == pair["right_id"] and int(pair["left_id"][1:]) >= 176:
            view.union(pair["left_path"], pair["right_path"])
    view_members = defaultdict(list)
    for path in by_path:
        view_members[view.find(path)].append(path)
    view_ids = {root: "view-v2:" + digest("\n".join(sorted(paths)).encode())[:20]
                for root, paths in view_members.items()}

    curated = []
    for src in inventory:
        path, label = src["relative_path"], src["source_label"]
        new = int(label[1:]) >= 176
        fs = flags[path]
        decision, reason = "include", "clear_visual_folder_proxy_reused_under_current_user_instruction"
        cohort = "new_id" if new else "historical_unselected"
        eligible = not bool(fs & (NOT_EVAL_FLAGS | NEAR_VIEW_FLAGS))
        constraint = "eligible_for_grouped_partition"
        basis = "current_user_v2_finalization_instruction+2026-11-18_completed_visual_audit"
        if label in reserved_labels:
            decision, reason, cohort = "exclude", "reserved_whole_Phase5_Test_ID_or_physical_eval_ID", "reserved"
        elif not new:
            eligible = False
            if path in selected:
                cohort, reason = "historical_development", "historical_selected_development_497_exact_byte_pixel_approval_reused"
                constraint, basis = "train_only", "historical_2026-11-02_proxy_approval+selected_fixed_manifest"
            else:
                decision, reason = "exclude", "historical_unselected_excluded_or_repeated_view_not_reinstated"
        elif fs & set(EXCLUDE_FLAGS):
            decision, reason = "exclude", ";".join(sorted({EXCLUDE_FLAGS[f] for f in fs if f in EXCLUDE_FLAGS}))
        elif label == "C435":
            reason = "user_same_carrier_all_images_no_white_or_cover_interpretation_corrected"
            basis = "2026-11-18_explicit_user_C435_same_carrier_clarification_bound_to_raw_SHA"
        elif fs & set(QUARANTINE_FLAGS):
            decision, reason = "quarantine", ";".join(sorted({QUARANTINE_FLAGS[f] for f in fs if f in QUARANTINE_FLAGS}))
        if decision != "include":
            eligible = False
            constraint = "not_assigned"
        if label in ({"C350", "C357"} | unresolved_labels) and decision == "include":
            constraint = "train_only"
        review = evaluation_review.get(path)
        # Positive, explicit actual viewing replaces the unsafe assumption that
        # an unflagged contact-sheet entry is a whole-body evaluation image.
        eligible = eligible and review is not None and review["eligible_gallery_query"]
        old = selected.get(path)
        curated.append({
            "source_label": label, "relative_path": path,
            "raw_sha256": src["sha256"], "pixel_sha256": src["pixel_sha256"],
            "bytes": src["bytes"], "drive_file_id": src["drive_file_id"],
            "format": src["format"], "frame_count": src["frame_count"],
            "width": src["width"], "height": src["height"],
            "decision": decision, "reason": reason, "cohort": cohort,
            "label_scope": "proxy", "label_basis": basis,
            "label_approved": str(decision == "include").lower(),
            "physical_identity_verified": str(label == "C435").lower(), "source_independence_verified": "false",
            "ai_status": "historical_user_reviewed_no_ai" if src["data_cohort"] == "historical_850" else "unverified_original_source_not_generated_by_this_work",
            "view_group": old["duplicate_view_group_id"] if old else view_ids[view.find(path)],
            "eligible_gallery_query": str(eligible).lower(),
            "gallery_query_reviewed": str(review is not None).lower(),
            "gallery_query_review_reason": review["reason"] if review else "not_in_fixed_Draft002_evaluation_review; training_only",
            "gallery_query_review_evidence": review["evidence_sheet"] if review else "",
            "partition_constraint": constraint,
            "frame0_approved": str(src["existing_frame0_review_reused"].lower() == "true").lower(),
            "frame_policy": "historical_user_approved_MPO_frame0" if src["existing_frame0_review_reused"].lower() == "true" else "single_frame_only",
            "visual_flags": ";".join(sorted(fs)),
            "visual_observation": (("USER CORRECTION: all current C435 photos show the same carrier; no white case and no cover. Prior white/cover interpretation is superseded. | Prior preliminary observation: "
                                     if label == "C435" else "") + " | ".join(dict.fromkeys(observations[path]))),
            "evidence_sheets": " | ".join(sorted(evidence[path])),
        })

    by_label = defaultdict(list)
    for row in curated:
        if row["decision"] == "include":
            by_label[row["source_label"]].append(row)
    for rows in by_label.values():
        eligible_views = {x["view_group"] for x in rows if x["eligible_gallery_query"] == "true"}
        if len(eligible_views) < 2:
            for row in rows:
                row["partition_constraint"] = "train_only"

    groups = [{"group_id": name, "source_labels": list(labels),
               "kind": "conservative_source_product_candidate",
               "source_relation": "unknown_not_confirmed_independent_or_shared",
               "identity_relation": "confirmed_distinct",
               "disposition": ("train_only_and_cross_id_negative_mask" if (name, labels) in UNRESOLVED_GROUPS
                               else "same_partition_and_same_eval_known_unknown_status"),
               "evidence": "audits/2026-11-18/cross-id-similarity-review.json+visual-a.json+visual-b.json"}
              for name, labels in SOURCE_GROUPS]
    # Preserve every explicit cross-ID visual relation, including subsets of an
    # existing broad component. Empty related_labels are not a license to infer
    # a new source; the separately documented display groups above cover those.
    explicit_visual = defaultdict(set)
    for row in a["image_reviews"] + b["findings"]:
        related = row.get("related_source_labels", row.get("related_labels", []))
        labels = tuple(sorted(set(related + [row["source_label"]]), key=lambda x: int(x[1:])))
        if len(labels) > 1:
            explicit_visual[labels].add(row["relative_path"])
    for labels, paths in sorted(explicit_visual.items()):
        groups.append({"group_id": "explicit-visual:" + ":".join(labels),
                       "source_labels": list(labels), "kind": "explicit_visual_related_labels",
                       "source_relation": "unverified_conservative_guard",
                       "identity_relation": "confirmed_distinct",
                       "disposition": "same_partition_and_same_eval_known_unknown_status",
                       "evidence": "audits/2026-11-18/visual-a.json+visual-b.json",
                       "evidence_paths": sorted(paths)})
    # Historical groups remain intact even when they have no current usable rows.
    for group in old_graph["groups"]:
        if len(group["source_labels"]) > 1:
            groups.append({"group_id": "historical:" + group["group_id"],
                           "source_labels": group["source_labels"],
                           "kind": "historical_leakage_component", "source_relation": "historical_contract",
                           "identity_relation": "historical_contract", "disposition": "same_partition",
                           "evidence": str(PHASE2 / "graph_groups.json")})
    # pHash cross-ID alone cannot license an independent-source evaluation split.
    groups.append({"group_id": "historical-distinct-source-guard-C98-C103",
                   "source_labels": ["C98", "C103"], "kind": "conservative_source_guard",
                   "source_relation": "unknown", "identity_relation": "confirmed_distinct",
                   "disposition": "same_partition", "evidence": str(PHASE2 / "review_inputs/pair_reviews.csv")})

    physical = []
    all_confirmed = [(labels, None) for labels in USER_DISTINCT]
    clarification_ids = ("C36-C381", "pastel-display-family", "tumi-retail-red-mat")
    for (_, labels), review_id in zip(FOLLOWUP_DISTINCT_GROUPS, clarification_ids):
        all_confirmed.extend((pair, review_id) for pair in combinations(labels, 2))
    for labels, review_id in all_confirmed:
        members = [x for x in inventory if x["source_label"] in labels]
        response = clarifications.get(review_id) if review_id else None
        physical.append({"source_labels": list(labels), "identity_relation": "confirmed_distinct",
                         "source_relation": "unknown", "product_relation": "unknown",
                         "reviewer": "user", "reviewed_date_seoul": "2026-11-18",
                         "evidence": response["exact_user_text"] if response else f"사용자 확인 결과: {labels[0]}/{labels[1]}: 서로 다른 캐리어",
                         "shared_background_user_confirmed": bool(response and response["shared_background_user_confirmed"]),
                         "scope": "different_physical_items_only_not_source_independence_or_AI_status",
                         "members": [{"source_label": x["source_label"], "relative_path": x["relative_path"],
                                      "raw_sha256": x["sha256"]} for x in members]})
    old_distinct = [{"source_labels": [p[0].removeprefix("proxy:"), p[1].removeprefix("proxy:")],
                     "identity_relation": "confirmed_distinct", "source_relation": "unknown",
                     "evidence": str(PHASE2 / "review_inputs/pair_reviews.csv")}
                    for p in old_graph["confirmed_distinct_identity_pairs"]]
    uncertain = [{"source_labels": list(pair), "identity_relation": "unresolved",
                  "source_group_id": name,
                  "training_disposition": "exclude_from_positive_and_SupCon_denominator_and_before_Triplet_negative_mining"}
                 for name, labels in UNRESOLVED_GROUPS for pair in combinations(labels, 2)]
    for pair in old_graph["uncertain_direct_identity_pairs"]:
        uncertain.append({"source_labels": [x.removeprefix("proxy:") for x in pair],
                          "identity_relation": "unresolved", "source_group_id": "historical_contract",
                          "training_disposition": "exclude_from_positive_and_SupCon_denominator_and_before_Triplet_negative_mining"})
    relations = {"schema": "carrier-v2-curation-relations-v1", "leakage_groups": groups,
                 "confirmed_distinct_pairs": physical + old_distinct,
                 "uncertain_identity_pairs": uncertain,
                 "physical_identity_merges": [],
                 "source_independence_verified": False,
                 "source_guard_scope": "all_known_filename_visual_phash_and_historical_candidate_relations; unknown internet provenance is not verified",
                 "unresolved_physical_relation_groups_train_only": [name for name, _ in UNRESOLVED_GROUPS],
                 "same_source_group_does_not_mean_same_identity_or_positive": True,
                 "proxy_positive_semantics": "same curated folder and distinct conservative view groups; not verified physical same-instance",
                 "historical_pair_reviews_sha256": digest((repo / PHASE2 / "review_inputs/pair_reviews.csv").read_bytes()),
                 "historical_pair_reviews_preserved": old_pairs}

    resolved_requests = [
        {"review_id": "within-ID-C435", "source_labels": ["C435"],
         "question_ko": "회색 천/스트랩 외피와 흰 모노그램 본체는 같은 캐리어의 커버 착탈 사진인가요, 서로 다른 대상인가요?",
         "pending_disposition": "whole_ID_quarantined_except_explicit_collages_excluded",
         "contact_sheets": ["/workspace/carrier-runs/audit-2026-11-18/media-v1/contact_sheets/C435.png"]},
        {"review_id": "C36-C381", "source_labels": ["C36", "C381"],
         "question_ko": "C36/C381은 서로 다른 실물인가요? 비슷한 벽·바닥 출처 관계는 별도로 미확인으로 유지합니다.",
         "pending_disposition": "same_partition_train_only_with_uncertain_negative_mask",
         "contact_sheets": ["/workspace/carrier-runs/audit-2026-11-18/cross-id-similarity-review/C36-C381.jpg"]},
        {"review_id": "pastel-display-family", "source_labels": list(SOURCE_GROUPS[4][1]),
         "question_ko": "C62/C421/C422/C430/C431/C432/C433 안에서 같은 실물을 나눈 ID가 있나요? 색·크기 차이와 출처 독립성은 별도입니다.",
         "pending_disposition": "same_partition_train_only_all_inter_ID_pairs_uncertain_masked",
         "contact_sheets": [f"/workspace/carrier-runs/audit-2026-11-18/media-v1/contact_sheets/{x}.png" for x in SOURCE_GROUPS[4][1]]},
        {"review_id": "tumi-retail-red-mat", "source_labels": list(SOURCE_GROUPS[5][1]),
         "question_ko": "C448/C452/C453/C454/C459 안에서 같은 실물을 나눈 ID가 있나요? 같은 매장처럼 보이는 출처는 별도 검증 대상입니다.",
         "pending_disposition": "same_partition_train_only_all_inter_ID_pairs_uncertain_masked",
         "contact_sheets": [f"/workspace/carrier-runs/audit-2026-11-18/media-v1/contact_sheets/{x}.png" for x in SOURCE_GROUPS[5][1]]},
    ]
    for request in resolved_requests:
        request["members"] = [{"source_label": x["source_label"], "relative_path": x["relative_path"],
                               "raw_sha256": x["sha256"]} for x in inventory if x["source_label"] in request["source_labels"]]
        response = clarifications[request["review_id"]]
        request["status"] = "resolved_by_explicit_user_reply"
        request["exact_user_reply"] = response["exact_user_text"]
        request["current_disposition"] = ("same_Proxy_ID_user_confirmed; two_collages_excluded; other_images_training_only"
                                          if request["review_id"] == "within-ID-C435" else
                                          "distinct_physical_IDs; source_guard_preserved; uncertain_negative_mask_removed")
        request.pop("pending_disposition")
    review = {"schema": "carrier-v2-focused-user-review-v1", "requests": [],
              "resolved_requests": resolved_requests,
              "not_a_request_to_reapprove_all_new_images": True,
              "optional_scope_exclusions": ["C331", "C335", "C481", "C483"],
              "excluded_scope_items_are_not_declared_label_errors": True}
    inputs = {str(path): digest((repo / path).read_bytes()) for path in INPUTS}
    summary = {"schema": "carrier-v2-curation-overlay-v1", "date_seoul": "2026-11-18",
               "input_sha256": inputs, "script_sha256": digest(Path(__file__).read_bytes()),
               "source_files": len(curated), "source_ids": len({x["source_label"] for x in curated}),
               "decisions": dict(Counter(x["decision"] for x in curated)),
               "decision_reason_counts": dict(Counter(x["reason"] for x in curated)),
               "included_ids": len(by_label), "included_files": sum(len(x) for x in by_label.values()),
               "included_historical_selected_files": sum(x["cohort"] == "historical_development" and x["decision"] == "include" for x in curated),
               "included_new_files": sum(x["cohort"] == "new_id" and x["decision"] == "include" for x in curated),
               "included_new_ids": len({x["source_label"] for x in curated if x["cohort"] == "new_id" and x["decision"] == "include"}),
               "new_user_confirmed_physical_distinct_pairs": len(physical),
               "uncertain_inter_ID_pairs_masked": len(uncertain),
               "within_ID_physical_ambiguity_quarantined": [],
               "user_C435_previous_white_cover_visual_interpretation_corrected": True,
               "whole_body_evaluation_images_actually_viewed": len(evaluation_review),
               "whole_body_evaluation_review_eligible": sum(row["eligible_gallery_query"] for row in evaluation_review.values()),
               "evaluation_image_eligibility_requires_explicit_positive_actual_viewing": True,
               "minimum_training_distinct_view_filter_applied_here": False,
               "final_split_created_here": False,
               "label_scope": "folder_proxy_only", "physical_identity_verified": False,
               "source_independence_verified": False, "new_source_AI_absence_verified": False,
               "originals_modified": False, "historical_audit_or_experiment_modified": False,
               "training_executed": False, "model_inference_executed": False,
               "limits": ["All final evaluation photographs require explicit full-body viewing in the separate Draft-002 review; most observations use contact sheets, with detailed followups recorded separately.",
                          "Different view groups exclude known/reviewed near repeats; independent capture sessions are not verified.",
                          "New labels are provisional folder Proxy labels, not physical instance certification.",
                          "Final split builder separately removes IDs with fewer than two total training view groups."]}
    excluded = [x for x in curated if x["decision"] != "include"]
    return {"curation.csv": csv_bytes(curated), "curation-summary.json": json_bytes(summary),
            "relations.json": json_bytes(relations), "physical-confirmations.json": json_bytes({"schema": "carrier-v2-user-physical-confirmations-v1", "confirmations": physical,
                "within_ID_confirmations": [clarifications["within-ID-C435"]]}),
            "review-remaining.json": json_bytes(review), "exclusions.csv": csv_bytes(excluded)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--output", type=Path, default=REPO / AUDIT / "v2-finalization")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == args.repo.resolve() or output.is_relative_to((args.repo / PHASE2).resolve()):
        raise ValueError("Curation output cannot overlap historical source")
    values = build(args.repo)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in values.items():
        write_new_or_identical(output / name, value)
    print(json.dumps(json.loads(values["curation-summary.json"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
