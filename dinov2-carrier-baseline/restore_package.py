"""Verify and restore carrier migration ZIPs without changing existing files.

Only payload entries declared in RESTORE_MANIFEST.json are extracted. The root
manifest is returned to callers, so code and data archives can share a target.
Use a separately trusted archive SHA-256 to authenticate its manifest as well.
This module requires only Python's standard library; it never runs model code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import secrets
import stat
import sys
import zipfile

MANIFEST_NAME = "RESTORE_MANIFEST.json"
CHUNK_SIZE = 1024 * 1024


class RestorePackageError(ValueError):
    """A restoration input or destination failed integrity/safety checks."""


def _fail(message):
    raise RestorePackageError(message)


def _digest(value, description):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        _fail(f"Invalid SHA-256: {description}")
    return value


def _integer(value, description, minimum=0):
    if type(value) is not int or value < minimum:
        _fail(f"Invalid integer: {description}")
    return value


def _relative(value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        _fail(f"Unsafe relative path: {value!r}")
    path = PurePosixPath(value)
    if (path.is_absolute() or ".." in path.parts or path.as_posix() != value
            or value == "." or PureWindowsPath(value).drive
            or any(0xD800 <= ord(c) <= 0xDFFF for c in value)):
        _fail(f"Unsafe relative path: {value!r}")
    return value


def _basename(value):
    _relative(value)
    if len(PurePosixPath(value).parts) != 1:
        _fail(f"Expected basename: {value!r}")
    return value


def _json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                _fail(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        _fail(f"Invalid JSON constant: {value}")

    try:
        result = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant)
    except (ValueError, UnicodeError) as exc:
        raise RestorePackageError(f"Invalid JSON: {exc}") from exc
    if not isinstance(result, dict):
        _fail("Expected JSON object")
    return result


def _manifest(value):
    if not isinstance(value, dict) or value.get("schema") != "carrier-restore-v1":
        _fail("Invalid restore manifest schema")
    if value.get("kind") not in {"code", "data"}:
        _fail("Invalid restore manifest kind")
    rows = value.get("files")
    if not isinstance(rows, list) or not rows:
        _fail("Manifest files must be a nonempty list")
    paths = set()
    for row in rows:
        if not isinstance(row, dict):
            _fail("Invalid manifest file row")
        path = _relative(row.get("path"))
        if path in paths or path == MANIFEST_NAME:
            _fail(f"Duplicate or reserved manifest path: {path}")
        paths.add(path)
        _digest(row.get("sha256"), path)
        _integer(row.get("bytes"), f"{path} bytes")
        mode = _integer(row.get("mode"), f"{path} mode")
        if mode > 0o777 or not mode & 0o400:
            _fail(f"Unsafe or unreadable file mode: {path}")
    for path in paths:
        if any(parent.as_posix() in paths for parent in PurePosixPath(path).parents if parent.as_posix() != "."):
            _fail(f"File/directory prefix collision: {path}")
    return value


def _regular(path):
    path = Path(path).expanduser().absolute()
    if path.is_symlink() or not path.is_file():
        _fail(f"Required regular file is missing or a symlink: {path}")
    return path


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_file(path, digest, size):
    path = _regular(path)
    if path.stat().st_size != size or _sha(path) != digest:
        _fail(f"File SHA-256/size mismatch: {path}")


def _zip_manifest(archive):
    entries = archive.infolist()
    seen = set()
    manifest_info = None
    for entry in entries:
        if entry.orig_filename != entry.filename or "\x00" in entry.orig_filename:
            _fail("NUL or altered ZIP member name")
        name = _relative(entry.filename[:-1] if entry.is_dir() else entry.filename)
        if name in seen:
            _fail(f"Duplicate ZIP member: {name}")
        seen.add(name)
        if entry.flag_bits & 1:
            _fail(f"Encrypted ZIP member: {name}")
        kind = stat.S_IFMT(entry.external_attr >> 16)
        allowed = {0, stat.S_IFDIR} if entry.is_dir() else {0, stat.S_IFREG}
        if kind not in allowed:
            _fail(f"Symlink or special ZIP member: {name}")
        if entry.is_dir() and entry.file_size:
            _fail(f"Nonempty ZIP directory: {name}")
        if name == MANIFEST_NAME:
            if entry.is_dir() or entry.file_size > 16 * CHUNK_SIZE:
                _fail("Invalid root restore manifest")
            manifest_info = entry
    if manifest_info is None:
        _fail("Missing root RESTORE_MANIFEST.json")
    manifest = _manifest(_json(archive.read(manifest_info)))
    paths = {row["path"] for row in manifest["files"]}
    parents = {parent.as_posix() for path in paths for parent in PurePosixPath(path).parents if parent.as_posix() != "."}
    files = {entry.filename for entry in entries if not entry.is_dir()}
    if files != paths | {MANIFEST_NAME}:
        _fail(f"Undeclared or missing ZIP payload: {sorted(files ^ (paths | {MANIFEST_NAME}))}")
    for entry in entries:
        if entry.is_dir() and entry.filename[:-1] not in parents:
            _fail(f"Undeclared ZIP directory: {entry.filename}")
    return manifest


def _read_member(archive, row):
    if archive.getinfo(row["path"]).file_size != row["bytes"]:
        _fail(f"ZIP member size mismatch: {row['path']}")
    digest = hashlib.sha256()
    count = 0
    with archive.open(row["path"]) as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
            count += len(chunk)
            yield chunk
    if count != row["bytes"] or digest.hexdigest() != row["sha256"]:
        _fail(f"ZIP member SHA-256/size mismatch: {row['path']}")


def verify_archive(archive, expected_sha256=None):
    """Validate all entries, CRCs, declared sizes/hashes; return its manifest."""
    path = _regular(archive)
    if expected_sha256 is not None:
        if _sha(path) != _digest(expected_sha256, "archive"):
            _fail(f"Archive SHA-256 mismatch: {path}")
    try:
        with zipfile.ZipFile(path) as zipped:
            manifest = _zip_manifest(zipped)
            for row in manifest["files"]:
                for _ in _read_member(zipped, row):
                    pass
    except (OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise RestorePackageError(f"Cannot verify ZIP: {exc}") from exc
    return manifest


def _root(path, must_exist=False):
    raw = Path(path).expanduser().absolute()
    if raw.is_symlink() or (raw.exists() and not raw.is_dir()):
        _fail(f"Destination must be a directory, not a symlink: {raw}")
    if must_exist and not raw.is_dir():
        _fail(f"Destination directory does not exist: {raw}")
    # Resolve OS aliases (e.g. macOS /tmp); traversal inside this root uses dirfd.
    return raw.resolve()


def _inside(root, relative):
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        if current.is_symlink():
            _fail(f"Destination symlink: {current}")
        if current.exists() and current != root / relative and not current.is_dir():
            _fail(f"Destination parent is not a directory: {current}")
    return current


def verify_tree(root, manifest):
    """Check every declared payload file; unrelated restored files are allowed."""
    manifest = _manifest(manifest)
    root = _root(root, must_exist=True)
    differences = []
    for row in manifest["files"]:
        path = _inside(root, row["path"])
        _check_file(path, row["sha256"], row["bytes"])
        if stat.S_IMODE(path.stat().st_mode) != row["mode"]:
            differences.append(row["path"])
    return {"status": "verified", "kind": manifest["kind"], "file_count": len(manifest["files"]),
            "total_bytes": sum(row["bytes"] for row in manifest["files"]), "mode_differences": differences}


def _parent_fd(root_fd, parts, create=False):
    fd = os.dup(root_fd)
    try:
        for part in parts:
            if create:
                try:
                    os.mkdir(part, 0o755, dir_fd=fd)
                except FileExistsError:
                    pass
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _publish(parent_fd, name, chunks, mode):
    temporary = ".carrier-restore-" + secrets.token_hex(12)
    fd = None
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent_fd)
        with os.fdopen(fd, "wb") as stream:
            fd = None
            for chunk in chunks:
                stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), mode)
        # link is atomic and refuses an existing destination; replace never used.
        os.link(temporary, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
    finally:
        if fd is not None:
            os.close(fd)
        try:
            os.unlink(temporary, dir_fd=parent_fd)
        except FileNotFoundError:
            pass


def extract_archive(archive, dest, expected_sha256=None):
    """Verify first, reject all existing conflicts, then add declared payloads."""
    manifest = verify_archive(archive, expected_sha256)
    root = _root(dest)
    missing = []
    # Complete collision preflight occurs before creating root or any file.
    for row in manifest["files"]:
        path = _inside(root, row["path"])
        if path.exists():
            _check_file(path, row["sha256"], row["bytes"])
        else:
            missing.append(row)
    try:
        root.mkdir(parents=True, exist_ok=True)
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            with zipfile.ZipFile(_regular(archive)) as zipped:
                if _zip_manifest(zipped) != manifest:
                    _fail("Archive manifest changed after verification")
                for row in missing:
                    parts = PurePosixPath(row["path"]).parts
                    parent_fd = _parent_fd(root_fd, parts[:-1], create=True)
                    try:
                        _publish(parent_fd, parts[-1], _read_member(zipped, row), row["mode"])
                    finally:
                        os.close(parent_fd)
        finally:
            os.close(root_fd)
    except (OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise RestorePackageError(f"Cannot extract ZIP safely: {exc}") from exc
    verify_tree(root, manifest)
    return manifest


def _parts_manifest(value):
    if value.get("schema") != "carrier-restore-parts-v1":
        _fail("Invalid parts index schema")
    _basename(value.get("archive_name"))
    _digest(value.get("archive_sha256"), "joined archive")
    _integer(value.get("archive_bytes"), "joined archive bytes")
    rows = value.get("parts")
    if not isinstance(rows, list) or not rows:
        _fail("Parts must be a nonempty list")
    seen = set()
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != number:
            _fail("Part indices must be ordered and consecutive from 1")
        name = _basename(row.get("name"))
        if name in seen:
            _fail(f"Duplicate part: {name}")
        seen.add(name)
        _digest(row.get("sha256"), name)
        _integer(row.get("bytes"), f"{name} bytes", minimum=1)
    if sum(row["bytes"] for row in rows) != value["archive_bytes"]:
        _fail("Part sizes do not sum to archive size")
    return value


def join_parts(index_path, output):
    """Validate transfer chunks and atomically assemble a new, exact archive."""
    index_path = _regular(index_path)
    try:
        index = _parts_manifest(_json(index_path.read_bytes()))
        combined = hashlib.sha256()
        for row in index["parts"]:
            part = _regular(index_path.parent / row["name"])
            digest = hashlib.sha256()
            count = 0
            with part.open("rb") as stream:
                for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
                    digest.update(chunk)
                    combined.update(chunk)
                    count += len(chunk)
            if count != row["bytes"] or digest.hexdigest() != row["sha256"]:
                _fail(f"Part SHA-256/size mismatch: {row['name']}")
        if combined.hexdigest() != index["archive_sha256"]:
            _fail("Combined archive SHA-256 mismatch")
        output = Path(output).expanduser().absolute()
        if output.is_symlink():
            _fail(f"Output is a symlink: {output}")
        sources = {index_path.resolve(), *((index_path.parent / row["name"]).resolve() for row in index["parts"])}
        if output.resolve() in sources:
            _fail("Output cannot overwrite an input file")
        reused = output.exists()
        if reused:
            _check_file(output, index["archive_sha256"], index["archive_bytes"])
        else:
            parent = _root(output.parent, must_exist=True)
            parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                def chunks():
                    overall = hashlib.sha256()
                    total = 0
                    for row in index["parts"]:
                        digest = hashlib.sha256()
                        size = 0
                        with _regular(index_path.parent / row["name"]).open("rb") as stream:
                            for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
                                digest.update(chunk)
                                overall.update(chunk)
                                size += len(chunk)
                                total += len(chunk)
                                yield chunk
                        if size != row["bytes"] or digest.hexdigest() != row["sha256"]:
                            _fail(f"Part changed during assembly: {row['name']}")
                    if total != index["archive_bytes"] or overall.hexdigest() != index["archive_sha256"]:
                        _fail("Combined archive SHA-256/size mismatch")
                _publish(parent_fd, output.name, chunks(), 0o644)
            finally:
                os.close(parent_fd)
    except OSError as exc:
        raise RestorePackageError(f"Cannot join parts safely: {exc}") from exc
    return {"status": "verified" if reused else "joined", "path": str(output),
            "sha256": index["archive_sha256"], "bytes": index["archive_bytes"],
            "parts": len(index["parts"]), "reused": reused}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("inspect", "verify", "extract", "verify-tree"):
        child = sub.add_parser(command)
        child.add_argument("--archive", required=True)
        child.add_argument("--sha256")
        if command in {"extract", "verify-tree"}:
            child.add_argument("--destination", required=True)
    join = sub.add_parser("join")
    join.add_argument("--parts-index", required=True)
    join.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "join":
            result = join_parts(args.parts_index, args.output)
        elif args.command == "extract":
            manifest = extract_archive(args.archive, args.destination, args.sha256)
            result = verify_tree(args.destination, manifest)
        else:
            manifest = verify_archive(args.archive, args.sha256)
            if args.command == "verify-tree":
                result = verify_tree(args.destination, manifest)
            else:
                result = {"status": "verified", "kind": manifest["kind"],
                          "file_count": len(manifest["files"]),
                          "total_bytes": sum(row["bytes"] for row in manifest["files"])}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (RestorePackageError, OSError) as exc:
        print(f"Restore failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
