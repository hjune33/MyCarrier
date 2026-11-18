"""Protect original bytes and prevent an audit download from overwriting data."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[1] / "materialize_audit_downloads.py"


def invoke(tmp_path, content=b"verified image bytes", expected=None, relative="C999/session01/photo.jpg", existing=None):
    downloaded = tmp_path / "downloaded"
    downloaded.write_bytes(content)
    source = {"files": [{"id": "fixture", "relative_path": relative, "bytes": len(content),
                          "expected_historical_sha256": expected}]}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(source))
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps([{"id": "fixture", "workspace_path": str(downloaded)}]))
    root = tmp_path / "mirror"
    root.mkdir()
    target = root / relative
    if existing is not None:
        target.parent.mkdir(parents=True)
        target.write_bytes(existing)
    output = tmp_path / "verified.json"
    result = subprocess.run([sys.executable, str(SCRIPT), "--manifest", str(manifest),
        "--receipt", str(receipt), "--data-root", str(root), "--output", str(output)],
        capture_output=True, text=True)
    return result, target, output


def test_verified_source_is_copied_readonly_and_historical_sha_is_recorded(tmp_path):
    content = b"verified image bytes"
    result, target, output = invoke(tmp_path, expected=hashlib.sha256(content).hexdigest())
    assert result.returncode == 0, result.stderr
    assert target.read_bytes() == content
    assert target.stat().st_mode & 0o222 == 0
    assert json.loads(output.read_text())["files"][0]["historical_sha_verified"] is True


def test_historical_digest_mismatch_cannot_be_reported_as_restored(tmp_path):
    result, target, output = invoke(tmp_path, expected="0" * 64)
    assert result.returncode != 0
    assert not target.exists()
    assert not output.exists()


def test_existing_different_data_is_never_overwritten(tmp_path):
    result, target, output = invoke(tmp_path, existing=b"original bytes")
    assert result.returncode != 0
    assert target.read_bytes() == b"original bytes"
    assert not output.exists()


def test_manifest_path_cannot_escape_new_mirror(tmp_path):
    result, _, output = invoke(tmp_path, relative="../escaped.jpg")
    assert result.returncode != 0
    assert not (tmp_path / "escaped.jpg").exists()
    assert not output.exists()
