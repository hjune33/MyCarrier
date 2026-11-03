"""Contact review tests use synthetic images only, never training/evaluation data."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_contacts import generate_contact_sheets


def test_contact_sheets_include_every_entry_and_failure_without_touching_source(tmp_path):
    root = tmp_path / "data"
    rows = []
    for index, session in enumerate(("session01", "session02")):
        file = root / "C21" / session / "같은_이름.png"
        file.parent.mkdir(parents=True)
        Image.new("RGB", (20, 40), (index * 120, 80, 20)).save(file)
        rows.append({"relative_path": file.relative_to(root).as_posix(), "source_label": "C21",
                     "session": session, "decision": "review_required", "decode_status": "ok",
                     "sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "reason": "identity_uncertain"})
    broken = root / "C21" / "session01" / "broken.jpg"
    broken.write_bytes(b"not an image")
    rows.append({"relative_path": broken.relative_to(root).as_posix(), "source_label": "C21",
                 "session": "session01", "decision": "excluded", "decode_status": "corrupt",
                 "sha256": hashlib.sha256(broken.read_bytes()).hexdigest(), "reason": "corrupt"})
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    output = tmp_path / "review"
    mapping = generate_contact_sheets(rows, root, output)
    assert set(mapping) == {"C21"}
    with Image.open(output / mapping["C21"]) as sheet:
        sheet.verify()
    with (output / "contact_index.csv").open(encoding="utf-8") as handle:
        cells = list(csv.DictReader(handle))
    assert len(cells) == 3
    assert {r["relative_path"] for r in cells} == {r["relative_path"] for r in rows}
    assert len({r["image_index"] for r in cells}) == 3
    assert next(r for r in cells if r["relative_path"].endswith("broken.jpg"))["render_error"]
    page = (output / "index.html").read_text()
    assert "같은_이름.png" in page
    assert "broken.jpg" in page
    assert "physical" in page
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_contact_generation_is_deterministic_and_escapes_html(tmp_path):
    root = tmp_path / "data"
    file = root / "C01" / "session01" / "<tag>&.png"
    file.parent.mkdir(parents=True)
    Image.new("RGBA", (100, 20), (0, 255, 0, 0)).save(file)
    rows = [{"relative_path": file.relative_to(root).as_posix(), "source_label": "C01",
             "session": "session01", "decision": "review_required", "decode_status": "ok"}]
    first, second = tmp_path / "first", tmp_path / "second"
    a = generate_contact_sheets(rows, root, first)
    b = generate_contact_sheets(rows, root, second)
    assert (first / a["C01"]).read_bytes() == (second / b["C01"]).read_bytes()
    assert "&lt;tag&gt;&amp;.png" in (first / "index.html").read_text()
    assert "<tag>" not in (first / "index.html").read_text()


def test_contact_output_cannot_overlap_originals(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    with pytest.raises(ValueError, match="overlap"):
        generate_contact_sheets([], root, root / "sheets")
    with pytest.raises(ValueError, match="overlap"):
        generate_contact_sheets([], root, tmp_path)


def test_contact_pagination_records_all_cells(tmp_path, monkeypatch):
    import audit_contacts
    monkeypatch.setattr(audit_contacts, "MAX_CELLS_PER_PAGE", 2)
    root = tmp_path / "data"
    file = root / "C01" / "session01" / "small.png"
    file.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), "red").save(file)
    rows = [{"relative_path": file.relative_to(root).as_posix(), "source_label": "C01",
             "session": "session01", "decision": "review_required", "decode_status": "ok"}
            for _ in range(5)]
    output = tmp_path / "output"
    generate_contact_sheets(rows, root, output)
    assert len(list((output / "contact_sheets").glob("*.png"))) == 3
    with (output / "contact_index.csv").open() as handle:
        cells = list(csv.DictReader(handle))
    assert len(cells) == 5
    assert {r["image_index"] for r in cells} == {"1", "2", "3", "4", "5"}
    assert len({r["sheet_path"] for r in cells}) == 3
