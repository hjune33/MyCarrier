"""Five-holdout registration regressions; all review records are synthetic."""
import csv

import pytest

from review_dataset import SCHEMAS, compile_reviews
from test_phase2_protocol import arrays, reservation_rows, rows_for, run
from test_phase2_review import prepared, read


def test_two_existing_and_three_awaiting_photos_complete_five_reservations(tmp_path):
    output, summary = run(tmp_path, rows_for([str(i) for i in range(120)]))
    assert summary["expected_auxiliary_holdouts"] == 5
    assert summary["reservation_complete"] is True
    assert summary["reserved_auxiliary_count"] == 5
    assert summary["awaiting_photo_auxiliary_count"] == 3
    assert summary["proxy_ready"] is True
    assert summary["physical_aux_ready"] is False
    future = [r for r in summary["reservation_registry"] if r["source_state"] == "awaiting_photos"]
    assert len(future) == 3
    assert all(r["reserved"] and r["source_labels"] == [] and r["reserved_image_count"] == 0 for r in future)
    assert all("future" not in r for r in arrays(output)[0])


def test_legacy_three_entries_are_readable_but_not_reservation_complete(tmp_path):
    _, holds = reservation_rows()
    old = [{k: v for k, v in h.items() if k != "source_state"} for h in holds[:2]]
    old.append({**old[0], "aux_id": "old_aux3", "source_labels": "C9002"})
    rows = rows_for([str(i) for i in range(120)]) + [dict(rows_for(["9002"])[0], review_state="review_required", target_id="")]
    _, summary = run(tmp_path, rows, holdouts=old)
    assert not summary["reservation_complete"]
    assert "exactly_five_auxiliary_reservations_required" in summary["block_reasons"]["proxy"]


def test_actual_named_c09_c10_and_future_ids_are_removed_from_all_proxy_folds(tmp_path):
    rows = rows_for([f"{i:02d}" for i in range(1, 121)])
    _, holds = reservation_rows()
    holds[0].update(aux_id="aux01", source_labels="C09")
    holds[1].update(aux_id="aux02", source_labels="C10")
    output, summary = run(tmp_path, rows, holdouts=holds)
    assert summary["reservation_complete"]
    with (output / "split_manifest.csv").open(encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    reserved = [r for r in records if r["source_label"] in {"C09", "C10"}]
    assert len(reserved) == 4
    assert {r["role"] for r in reserved} == {"auxiliary_reserved"}
    assert {r["split"] for r in reserved} == {"reserved"}
    assert all(r["source_label"] not in {"C09", "C10"} for r in records if r["split"] in {"train", "validation", "test"})


@pytest.mark.parametrize("change,match", [
    ({"source_labels": "C09"}, "must not claim"),
    ({"capture_status": "complete"}, "cannot claim"),
    ({"source_state": "typo"}, "source_state"),
])
def test_future_registry_does_not_hide_invalid_existing_mapping(tmp_path, change, match):
    _, holds = reservation_rows()
    holds[2].update(change)
    with pytest.raises(ValueError, match=match):
        run(tmp_path, rows_for(["09", "10"]), holdouts=holds)


def test_prepare_has_five_unapproved_registry_rows(tmp_path):
    _, _, reviews = prepared(tmp_path)
    holds = read(reviews / "holdouts.csv")
    assert len(holds) == 5
    assert [r["aux_id"] for r in holds] == [f"aux{i:02d}" for i in range(1, 6)]
    assert all(not r["reservation_status"] and not r["reviewer"] and not r["evidence"] for r in holds)


def test_old_holdout_csv_header_is_supported_without_rewriting_input(tmp_path):
    data, audit, reviews = prepared(tmp_path)
    path = reviews / "holdouts.csv"
    fields = [field for field in SCHEMAS["holdouts.csv"] if field != "source_state"]
    old = [{key: row[key] for key in fields} for row in read(path)[:3]]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(old)
    before = path.read_bytes()
    summary = compile_reviews(audit, data, reviews, tmp_path / "compiled")
    assert path.read_bytes() == before
    assert not summary["reservation_complete"]
    assert "exactly_five_auxiliary_reservations_required" in summary["block_reasons"]["proxy"]
