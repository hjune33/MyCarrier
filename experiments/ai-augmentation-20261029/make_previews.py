"""Dataset preparation visual; never presents unmeasured model performance."""
import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    manifest = json.loads((HERE / "manifest.json").read_text())
    groups = defaultdict(lambda: defaultdict(list))
    for row in manifest["images"]:
        groups[row["carrier_id"]][row["role"]].append(row)
    width, height = 220, 260
    board = Image.new("RGB", (5 * width, 4 * height + 36), "white")
    draw = ImageDraw.Draw(board)
    for column, label in enumerate(["A real gallery", "B added AI", "C added real", "Real query 1", "Real query 2"]):
        draw.text((column * width + 7, 8), label, fill="black")
    for index, (carrier, roles) in enumerate(sorted(groups.items())):
        for column, role in enumerate(["gallery", "ai", "control", "query", "query"]):
            offset = 1 if column == 4 else 0
            rows = roles[role]
            x, y = column * width, index * height + 36
            draw.text((x + 6, y + 3), carrier.removeprefix("MC_005_"), fill="black")
            if offset >= len(rows):
                draw.text((x + 12, y + 100), "No second query", fill="gray")
                continue
            row = rows[offset]
            with Image.open(ROOT / row["path"]) as image:
                tile = image.convert("RGB")
                tile.thumbnail((width - 8, height - 40))
            board.paste(tile, (x + (width - tile.width) // 2, y + 22))
    board.save(HERE / "dataset-preview.webp", quality=88)
    with (HERE / "comparison-status.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment", "gallery_images", "candidate_ids", "queries",
                                                    "top1_accuracy", "top3_accuracy", "mean_margin", "status"])
        writer.writeheader()
        for exp, count in [("A", 4), ("B", 8), ("C", 8)]:
            writer.writerow(dict(experiment=exp, gallery_images=count, candidate_ids=4, queries=5,
                                 status="not_measured_model_download_blocked"))
    with (HERE / "query-inventory.csv").open("w", newline="") as handle:
        fields = ["image_id", "carrier_id", "source_id", "path", "sha256", "status"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in manifest["images"]:
            if row["role"] == "query":
                writer.writerow({**{k: row[k] for k in fields[:-1]}, "status": "prepared_no_model_search"})


if __name__ == "__main__":
    main()
