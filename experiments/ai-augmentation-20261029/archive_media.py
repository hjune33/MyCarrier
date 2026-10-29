"""Preserve required dataset bytes outside Git; verify the completed ZIP hashes."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "datasets/ai-augmentation-20261029"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((HERE / "manifest.json").read_text())
    provenance = json.loads((HERE / "input-provenance.json").read_text())
    generations = json.loads((HERE / "generation-verification.json").read_text())
    files = {DATA / "source-manifest.json", *DATA.joinpath("originals").glob("*.jpg")}
    files.update(ROOT / row["path"] for row in manifest["images"])
    files.update(ROOT / row["tight_crop_path"] for row in provenance["real_records"])
    files.update(ROOT / row["preserved_path"] for row in generations["records"])
    # Full tool output paths are included for replay of the original receipt paths.
    tool_outputs = {Path(row["output_path"]) for row in generations["records"]}
    target = DATA / "MEDIA_BACKUP.zip"
    if target.exists():
        raise FileExistsError("Backup already exists; preserve it before making another")
    records = []
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(files):
            arcname = str(path.relative_to(ROOT))
            archive.write(path, arcname)
            records.append(dict(path=arcname, sha256=sha(path), bytes=path.stat().st_size))
        for path in sorted(tool_outputs):
            arcname = str(Path("tool-output-backup") / path.name)
            archive.write(path, arcname)
            records.append(dict(path=arcname, restore_path=str(path), sha256=sha(path), bytes=path.stat().st_size))
        archive.writestr("MEDIA_INVENTORY.json", json.dumps(records, indent=2))
    with ZipFile(target) as archive:
        for record in records:
            if hashlib.sha256(archive.read(record["path"])).hexdigest() != record["sha256"]:
                raise ValueError(f"ZIP content SHA mismatch: {record['path']}")
    result = dict(path=str(target), bytes=target.stat().st_size, sha256=sha(target),
                  n_verified_files=len(records), all_archive_content_sha256_verified=True,
                  restore="Unzip dataset entries at repository root. Restore tool-output-backup files to output_path in generation-receipts.json before rerunning preparation. Existing metadata uses /workspace/MyCarrier paths.")
    (HERE / "media-backup.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
