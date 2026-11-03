"""Restoration tests use synthetic archives; no dataset/model is modified."""
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import warnings
import zipfile

import pytest

from restore_package import (
    MANIFEST_NAME, RestorePackageError, extract_archive, join_parts,
    verify_archive, verify_tree,
)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def make_zip(tmp_path, files=None, kind="data", manifest_change=None, extra=None):
    files = files if files is not None else {"datasets/C21/session01/실제.png": b"original image bytes", "runs/protocol.json": b'{"seed":42}'}
    manifest = {"schema": "carrier-restore-v1", "kind": kind, "metadata": {"test": True}, "files": [
        {"path": name, "sha256": sha(data), "bytes": len(data), "mode": 0o444 if name.startswith("datasets/") else 0o644}
        for name, data in files.items()
    ]}
    if manifest_change:
        manifest_change(manifest)
    archive = tmp_path / ("fixture-" + str(len(list(tmp_path.glob("*.zip")))) + ".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as zipped:
        zipped.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False))
        for name, data in files.items():
            zipped.writestr(name, data)
        if extra:
            for name, data in extra:
                zipped.writestr(name, data)
    return archive, manifest


def test_roundtrip_readonly_originals_and_same_root_manifests(tmp_path):
    data, data_manifest = make_zip(tmp_path)
    code, code_manifest = make_zip(tmp_path, {"MyCarrier/restore.py": b"print('safe')"}, kind="code")
    destination = tmp_path / "new-cloud"
    assert verify_archive(data, sha(data.read_bytes())) == data_manifest
    assert extract_archive(data, destination, sha(data.read_bytes())) == data_manifest
    extract_archive(code, destination)
    assert not (destination / MANIFEST_NAME).exists()
    assert (destination / data_manifest["files"][0]["path"]).read_bytes() == b"original image bytes"
    assert stat.S_IMODE((destination / data_manifest["files"][0]["path"]).stat().st_mode) == 0o444
    assert verify_tree(destination, data_manifest)["file_count"] == 2
    assert verify_tree(destination, code_manifest)["file_count"] == 1
    assert verify_tree(destination, data_manifest)["mode_differences"] == []


def test_existing_identical_files_are_not_changed(tmp_path):
    archive, manifest = make_zip(tmp_path)
    dest = tmp_path / "restored"
    extract_archive(archive, dest)
    path = dest / manifest["files"][0]["path"]
    path.chmod(0o640)
    old = path.stat()
    extract_archive(archive, dest)
    new = path.stat()
    assert (old.st_mtime_ns, old.st_ino, old.st_mode) == (new.st_mtime_ns, new.st_ino, new.st_mode)
    assert verify_tree(dest, manifest)["mode_differences"] == [manifest["files"][0]["path"]]


def test_conflict_preflight_does_not_create_earlier_files(tmp_path):
    archive, _ = make_zip(tmp_path, {"first/new.txt": b"new", "later.txt": b"original"})
    dest = tmp_path / "restored"
    dest.mkdir()
    (dest / "later.txt").write_bytes(b"different")
    with pytest.raises(RestorePackageError, match="mismatch"):
        extract_archive(archive, dest)
    assert not (dest / "first").exists()
    assert (dest / "later.txt").read_bytes() == b"different"


@pytest.mark.parametrize("location", ["root", "parent", "file"])
def test_destination_symlinks_are_rejected(tmp_path, location):
    archive, _ = make_zip(tmp_path, {"parent/file": b"original"})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_bytes(b"original")
    dest = tmp_path / "dest"
    if location == "root":
        dest.symlink_to(outside, target_is_directory=True)
    else:
        dest.mkdir()
        if location == "parent":
            (dest / "parent").symlink_to(outside, target_is_directory=True)
        else:
            (dest / "parent").mkdir()
            (dest / "parent/file").symlink_to(outside / "file")
    with pytest.raises(RestorePackageError, match="symlink"):
        extract_archive(archive, dest)
    assert (outside / "file").read_bytes() == b"original"


@pytest.mark.parametrize("unsafe", ["../escape", "/absolute", "C:/drive", "C:drive", "a\\b", "./a", "a//b", "."])
def test_unsafe_manifest_paths_rejected(tmp_path, unsafe):
    archive, _ = make_zip(tmp_path, manifest_change=lambda m: m["files"][0].update(path=unsafe))
    with pytest.raises(RestorePackageError, match="Unsafe"):
        verify_archive(archive)


@pytest.mark.parametrize("field,value", [("sha256", "f" * 64), ("bytes", 1), ("mode", 0o4755), ("mode", True)])
def test_manifest_hash_size_and_mode_validation(tmp_path, field, value):
    archive, _ = make_zip(tmp_path, manifest_change=lambda m: m["files"][0].update({field: value}))
    with pytest.raises(RestorePackageError):
        verify_archive(archive)


def test_prefix_collision_rejected(tmp_path):
    archive, _ = make_zip(tmp_path, {"a": b"1", "a/b": b"2"})
    with pytest.raises(RestorePackageError, match="prefix collision"):
        verify_archive(archive)


@pytest.mark.parametrize("extra", ["undeclared.txt", "unrelated/"])
def test_undeclared_payload_or_directory_rejected(tmp_path, extra):
    archive, _ = make_zip(tmp_path, extra=[(extra, b"")])
    with pytest.raises(RestorePackageError, match="Undeclared"):
        verify_archive(archive)


def test_missing_payload_rejected(tmp_path):
    archive, _ = make_zip(tmp_path, manifest_change=lambda m: m["files"].append(
        {"path": "missing", "sha256": sha(b"x"), "bytes": 1, "mode": 0o644}))
    with pytest.raises(RestorePackageError, match="missing ZIP payload"):
        verify_archive(archive)


@pytest.mark.parametrize("duplicate", ["runs/protocol.json", "datasets/", MANIFEST_NAME])
def test_duplicate_zip_entries_rejected(tmp_path, duplicate):
    archive, _ = make_zip(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(archive, "a") as zipped:
            if duplicate.endswith("/"):
                zipped.writestr(duplicate, b"")
            zipped.writestr(duplicate, b"")
    with pytest.raises(RestorePackageError, match="Duplicate"):
        verify_archive(archive)


@pytest.mark.parametrize("kind", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFSOCK])
def test_symlink_and_special_members_rejected(tmp_path, kind):
    archive, _ = make_zip(tmp_path)
    info = zipfile.ZipInfo("special")
    info.create_system = 3
    info.external_attr = (kind | 0o777) << 16
    with zipfile.ZipFile(archive, "a") as zipped:
        zipped.writestr(info, b"somewhere")
    with pytest.raises(RestorePackageError, match="special ZIP member"):
        verify_archive(archive)


def test_zip_crc_corruption_rejected_before_destination_created(tmp_path):
    archive, _ = make_zip(tmp_path, {"original": b"UNIQUE PAYLOAD MARKER"})
    raw = archive.read_bytes()
    archive.write_bytes(raw.replace(b"UNIQUE PAYLOAD MARKER", b"MUTATE PAYLOAD MARKER"))
    with pytest.raises(RestorePackageError, match="CRC"):
        extract_archive(archive, tmp_path / "not-created")
    assert not (tmp_path / "not-created").exists()


def test_external_archive_hash_mismatch(tmp_path):
    archive, _ = make_zip(tmp_path)
    with pytest.raises(RestorePackageError, match="Archive SHA-256"):
        verify_archive(archive, "0" * 64)


def test_encrypted_zip_member_rejected(tmp_path):
    archive, _ = make_zip(tmp_path)
    raw = bytearray(archive.read_bytes())
    central = raw.index(b"PK\x01\x02")
    flags = struct.unpack_from("<H", raw, central + 8)[0]
    struct.pack_into("<H", raw, central + 8, flags | 1)
    archive.write_bytes(raw)
    with pytest.raises(RestorePackageError, match="Encrypted"):
        verify_archive(archive)


def test_nul_zip_member_name_rejected(tmp_path):
    archive, _ = make_zip(tmp_path, {"original": b"bytes"})
    raw = bytearray(archive.read_bytes())
    central = raw.index(b"PK\x01\x02", raw.index(b"PK\x01\x02") + 1)
    assert raw[central + 46:central + 54] == b"original"
    raw[central + 49] = 0
    archive.write_bytes(raw)
    with pytest.raises(RestorePackageError, match="NUL"):
        verify_archive(archive)


def test_declared_parent_directory_entries_supported(tmp_path):
    archive, _ = make_zip(tmp_path)
    with zipfile.ZipFile(archive, "a") as zipped:
        zipped.writestr("datasets/", b"")
        zipped.writestr("runs/", b"")
    assert len(verify_archive(archive)["files"]) == 2


def test_duplicate_json_keys_rejected(tmp_path):
    archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr(MANIFEST_NAME, '{"schema":"carrier-restore-v1","schema":"other"}')
    with pytest.raises(RestorePackageError, match="Duplicate JSON key"):
        verify_archive(archive)


def test_verify_tree_tamper_missing_and_unrelated_files(tmp_path):
    archive, manifest = make_zip(tmp_path, {"file": b"original"})
    dest = tmp_path / "dest"
    extract_archive(archive, dest)
    (dest / "unrelated").write_bytes(b"allowed")
    assert verify_tree(dest, manifest)["file_count"] == 1
    (dest / "file").write_bytes(b"modified")
    with pytest.raises(RestorePackageError, match="mismatch"):
        verify_tree(dest, manifest)
    (dest / "file").unlink()
    with pytest.raises(RestorePackageError, match="missing"):
        verify_tree(dest, manifest)


def make_parts(tmp_path):
    archive, _ = make_zip(tmp_path)
    data = archive.read_bytes()
    rows = []
    for number, start in enumerate(range(0, len(data), 91), 1):
        content = data[start:start + 91]
        name = f"carrier.zip.part{number:03}"
        (tmp_path / name).write_bytes(content)
        rows.append({"name": name, "sha256": sha(content), "bytes": len(content), "index": number})
    index = {"schema": "carrier-restore-parts-v1", "archive_name": "carrier.zip", "archive_sha256": sha(data),
             "archive_bytes": len(data), "parts": rows}
    index_path = tmp_path / "parts.json"
    index_path.write_text(json.dumps(index))
    return index_path, index, data


def test_join_exact_zip_roundtrip_and_existing_output_untouched(tmp_path):
    index_path, index, original = make_parts(tmp_path)
    output = tmp_path / "joined.zip"
    summary = join_parts(index_path, output)
    assert summary["sha256"] == index["archive_sha256"]
    assert output.read_bytes() == original
    verify_archive(output)
    before = output.stat()
    assert join_parts(index_path, output)["reused"] is True
    assert (output.stat().st_mtime_ns, output.stat().st_ino) == (before.st_mtime_ns, before.st_ino)


@pytest.mark.parametrize("problem", ["missing", "tamper", "duplicate", "gap", "unordered", "traversal", "overall_hash", "size", "empty"])
def test_bad_parts_never_publish_archive(tmp_path, problem):
    index_path, index, _ = make_parts(tmp_path)
    if problem == "missing":
        (tmp_path / index["parts"][0]["name"]).unlink()
    elif problem == "tamper":
        (tmp_path / index["parts"][0]["name"]).write_bytes(b"corrupt")
    elif problem == "duplicate":
        index["parts"][1]["name"] = index["parts"][0]["name"]
    elif problem == "gap":
        index["parts"][1]["index"] = 3
    elif problem == "unordered":
        index["parts"] = list(reversed(index["parts"]))
    elif problem == "traversal":
        index["parts"][0]["name"] = "../escape"
    elif problem == "overall_hash":
        index["archive_sha256"] = "0" * 64
    elif problem == "size":
        index["archive_bytes"] += 1
    else:
        index["parts"] = []
    index_path.write_text(json.dumps(index))
    output = tmp_path / "joined.zip"
    with pytest.raises(RestorePackageError):
        join_parts(index_path, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".carrier-restore-*"))


def test_join_existing_different_output_preserved(tmp_path):
    index_path, _, _ = make_parts(tmp_path)
    output = tmp_path / "existing.zip"
    output.write_bytes(b"do not overwrite")
    with pytest.raises(RestorePackageError, match="mismatch"):
        join_parts(index_path, output)
    assert output.read_bytes() == b"do not overwrite"


def test_join_existing_output_does_not_hide_inconsistent_parts_index(tmp_path):
    index_path, index, original = make_parts(tmp_path)
    output = tmp_path / "existing.zip"
    output.write_bytes(original)
    first = index["parts"][0]
    changed = b"x" * first["bytes"]
    (tmp_path / first["name"]).write_bytes(changed)
    first["sha256"] = sha(changed)
    index_path.write_text(json.dumps(index))
    with pytest.raises(RestorePackageError, match="Combined archive SHA"):
        join_parts(index_path, output)
    assert output.read_bytes() == original


def test_join_part_symlink_rejected(tmp_path):
    index_path, index, _ = make_parts(tmp_path)
    part = tmp_path / index["parts"][0]["name"]
    part.rename(tmp_path / "realpart")
    part.symlink_to(tmp_path / "realpart")
    with pytest.raises(RestorePackageError, match="symlink"):
        join_parts(index_path, tmp_path / "joined.zip")


def test_cli_success_and_nonzero_integrity_failure(tmp_path):
    archive, _ = make_zip(tmp_path)
    script = Path(__file__).resolve().parents[1] / "restore_package.py"
    success = subprocess.run([sys.executable, str(script), "verify", "--archive", str(archive)], capture_output=True, text=True)
    assert success.returncode == 0
    assert json.loads(success.stdout)["file_count"] == 2
    failure = subprocess.run([sys.executable, str(script), "verify", "--archive", str(archive), "--sha256", "0" * 64], capture_output=True, text=True)
    assert failure.returncode == 2
    assert "Restore failed" in failure.stderr
    assert not failure.stdout
