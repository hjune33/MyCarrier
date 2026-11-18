"""Durable one-shot guards and saved-shard recovery for the new v2 Test.

No model, image, or inference code is imported. An existing or partial claim is
never removed, overwritten, or interpreted as permission to infer again.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import uuid

import fcntl

SCHEMA = 'mycarrier-phase10-one-shot-v1'
_SHA = frozenset('0123456789abcdef')


class OneShotError(ValueError):
    """Existing, incomplete, changed, or unsafe one-shot evidence."""


def canonical_sha256(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def _is_sha(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= _SHA


def _path(path):
    path = Path(path)
    if not path.is_absolute() or '..' in path.parts:
        raise OneShotError('Ledger/artifact paths must be absolute without parent traversal')
    cursor = path
    while cursor != cursor.parent:
        if cursor.is_symlink():
            raise OneShotError('Symlink aliases are not valid immutable evidence paths')
        cursor = cursor.parent
    return path


def _parent_fd(path, *, create):
    """Open every parent component without following symlinks, including races."""
    path = _path(path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    current = os.open('/', flags)
    try:
        for component in path.parts[1:-1]:
            if create:
                try:
                    os.mkdir(component, mode=0o700, dir_fd=current)
                    os.fsync(current)
                except FileExistsError:
                    pass
            following = os.open(component, flags, dir_fd=current)
            os.close(current)
            current = following
        return current
    except BaseException:
        os.close(current)
        raise


def _read(path):
    path = _path(path)
    parent = _parent_fd(path, create=False)
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, 'rb') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OneShotError('Expected a regular immutable evidence file')
            return stream.read()
    finally:
        os.close(parent)


def _read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise OneShotError('Duplicate evidence JSON key')
            result[key] = value
        return result
    try:
        return json.loads(_read(path), object_pairs_hook=unique,
                          parse_constant=lambda value: (_ for _ in ()).throw(OneShotError('Nonfinite JSON')))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OneShotError('Partial or invalid evidence; never retry inference') from exc


def _exclusive_json(path, value):
    raw = _json_bytes(value) + b'\n'  # Serialize before reserving any path.
    path = _path(path)
    parent = _parent_fd(path, create=True)
    try:
        try:
            fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=parent)
        except FileExistsError as exc:
            raise OneShotError('One-shot evidence already exists; reuse saved results, never rerun inference') from exc
        with os.fdopen(fd, 'wb') as stream:
            # Even a crash while writing leaves a blocker; failed writes are not removed.
            os.fsync(parent)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(parent)
    finally:
        os.close(parent)


def validate_binding(binding):
    if not isinstance(binding, dict):
        raise OneShotError('One-shot binding must be a JSON object')
    hashes = ('dataset_lock_sha256', 'checkpoint_sha256', 'protocol_sha256', 'test_rows_sha256')
    if any(not _is_sha(binding.get(key)) for key in hashes):
        raise OneShotError('One-shot binding requires dataset/model/protocol/Test-row SHA pins')
    code = binding.get('code_sha256')
    if (not isinstance(code, dict) or not code or any(not isinstance(k, str) or not k
            or not _is_sha(v) for k, v in code.items())):
        raise OneShotError('Missing pinned inference/evaluation code')
    if type(binding.get('expected_images')) is not int or binding['expected_images'] < 1:
        raise OneShotError('Invalid fixed Test population')
    for key in ('source_root', 'output_dir'):
        if not isinstance(binding.get(key), str):
            raise OneShotError('Source and intended output need absolute paths')
        _path(binding[key])
    guards = binding.get('guard_paths')
    if (not isinstance(guards, list) or len(guards) < 2
            or any(not isinstance(p, str) for p in guards)):
        raise OneShotError('Binding needs stable experiment and dataset guard paths')
    guard_paths = [_path(path) for path in guards]
    if len(set(guard_paths)) != len(guard_paths):
        raise OneShotError('Repeated guard paths cannot protect a Test claim')
    try:
        _json_bytes(binding)
    except (TypeError, ValueError) as exc:
        raise OneShotError('Binding must be finite JSON') from exc
    return canonical_sha256(binding)


def acquire_guard(guard_path, binding, *, claim_group_id=None):
    """Exclusively reserve one stable guard. Existing/partial claims always block."""
    digest = validate_binding(binding)
    guard_path = _path(guard_path)
    if str(guard_path) not in binding['guard_paths']:
        raise OneShotError('Guard path is outside the frozen binding')
    record = {'schema': SCHEMA, 'status': 'claimed_before_test_inference',
              'claim_group_id': claim_group_id or uuid.uuid4().hex,
              'claimed_at_utc': datetime.now(timezone.utc).isoformat(),
              'guard_path': str(guard_path), 'binding_sha256': digest, 'binding': binding,
              'inference_replay_allowed': False,
              'failure_recovery': 'Saved complete immutable embedding shards only; missing rows must never be inferred again'}
    _exclusive_json(guard_path, record)
    return record


def claim_once(guard_paths, binding):
    """Acquire both stable guards before inference; retain blockers on any error.

    Put one guard in the fixed experiment directory and one beside the immutable
    dataset/checkpoint. The caller must not derive either name from output paths.
    """
    validate_binding(binding)
    paths = [_path(p) for p in guard_paths]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise OneShotError('Need distinct stable experiment and dataset guards')
    if set(map(str, paths)) != set(binding['guard_paths']):
        raise OneShotError('Claim guard set differs from frozen binding')
    group = uuid.uuid4().hex
    # Identical acquisition order prevents two claimers from each owning one guard.
    return [acquire_guard(path, binding, claim_group_id=group) for path in sorted(paths)]


def verify_guard(guard_path, binding):
    digest = validate_binding(binding)
    record = _read_json(guard_path)
    if (not isinstance(record, dict) or record.get('schema') != SCHEMA
            or record.get('binding_sha256') != digest or record.get('binding') != binding
            or record.get('guard_path') != str(_path(guard_path))
            or record.get('status') != 'claimed_before_test_inference'
            or record.get('inference_replay_allowed') is not False):
        raise OneShotError('Claim is incomplete, moved, or bound to different frozen inputs')
    return record


def verify_claims(binding):
    validate_binding(binding)
    records = [verify_guard(path, binding) for path in binding['guard_paths']]
    if len({record.get('claim_group_id') for record in records}) != 1:
        raise OneShotError('Stable guards belong to different claim attempts')
    return records


def _parse_events(raw, digest):
    if raw and not raw.endswith(b'\n'):
        raise OneShotError('Partial event log; preserve it and do not infer again')
    previous = '0' * 64
    records = []
    for sequence, line in enumerate(raw.splitlines()):
        try:
            record = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OneShotError('Invalid event log') from exc
        if not isinstance(record, dict):
            raise OneShotError('Invalid event record')
        unsigned = {k: v for k, v in record.items() if k != 'record_sha256'}
        if (record.get('binding_sha256') != digest or record.get('sequence') != sequence
                or record.get('previous_record_sha256') != previous
                or record.get('record_sha256') != canonical_sha256(unsigned)):
            raise OneShotError('Event log hash chain/binding differs')
        previous = record['record_sha256']
        records.append(record)
    return records


def append_event(event_path, binding, event, details=None):
    """Append a locked, fsynced hash-chain event; partial logs are never repaired."""
    digest = validate_binding(binding)
    if not isinstance(event, str) or not event.strip() or event != event.strip():
        raise OneShotError('Expected a nonempty event name')
    details = {} if details is None else details
    if not isinstance(details, dict):
        raise OneShotError('Event details must be a JSON object')
    _json_bytes(details)
    path = _path(event_path)
    parent = _parent_fd(path, create=True)
    try:
        flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW
        try:
            # Separate exclusive first publication from opening an existing log.
            # On this macOS host, simultaneous openat(O_CREAT) on the same new
            # name produced ENOENT despite a valid, existing parent directory.
            # Do not retry ENOENT or silently repair a missing/partial log.
            fd = os.open(path.name, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
            created = True
        except FileExistsError:
            fd = os.open(path.name, flags, dir_fd=parent)
            created = False
        with os.fdopen(fd, 'r+b') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            if created:
                os.fsync(parent)
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OneShotError('Event log is not a regular file')
            stream.seek(0)
            previous = _parse_events(stream.read(), digest)
            record = {'schema': SCHEMA, 'sequence': len(previous), 'event': event,
                      'at_utc': datetime.now(timezone.utc).isoformat(), 'binding_sha256': digest,
                      'previous_record_sha256': previous[-1]['record_sha256'] if previous else '0' * 64,
                      'details': details}
            record['record_sha256'] = canonical_sha256(record)
            stream.write(_json_bytes(record) + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
            os.fsync(parent)
            return record
    finally:
        os.close(parent)


def read_events(event_path, binding):
    return _parse_events(_read(event_path), validate_binding(binding))


def _validate_vectors(embeddings, indices, binding):
    import numpy as np
    vectors, indices = np.asarray(embeddings), np.asarray(indices)
    if (vectors.dtype != np.float32 or vectors.ndim != 2 or vectors.shape[1] != 128
            or not len(vectors) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=2e-5, rtol=0)
            or indices.dtype != np.int64 or indices.shape != (len(vectors),)
            or len(np.unique(indices)) != len(indices)
            or np.any(indices < 0) or np.any(indices >= binding['expected_images'])
            or (len(indices) > 1 and not np.all(np.diff(indices) == 1))):
        raise OneShotError('Embedding shard dtype/shape/unit norm/ordered row indices differ')
    return vectors, indices


def _artifact(path):
    raw = _read(path)
    if not raw:
        raise OneShotError('Immutable artifact is empty')
    return {'path': str(_path(path)), 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}


def write_embedding_shard_once(path, embeddings, row_indices, binding):
    """Persist one complete NPZ batch exclusively; a partial file stays blocked."""
    import numpy as np
    digest = validate_binding(binding)
    verify_claims(binding)
    vectors, indices = _validate_vectors(embeddings, row_indices, binding)
    path = _path(path)
    parent = _parent_fd(path, create=True)
    try:
        try:
            fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=parent)
        except FileExistsError as exc:
            raise OneShotError('Embedding shard exists; never overwrite or re-infer its rows') from exc
        with os.fdopen(fd, 'wb') as stream:
            os.fsync(parent)
            np.savez(stream, embeddings=vectors, row_indices=indices,
                     binding_sha256=np.asarray(digest))
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(parent)
    finally:
        os.close(parent)
    return {**_artifact(path), 'row_count': len(indices), 'row_indices': indices.tolist()}


def verify_shards(binding, embedding_shards):
    """Verify exact persisted bytes and complete one-pass Test row coverage."""
    import io
    import numpy as np
    digest = validate_binding(binding)
    verify_claims(binding)
    if not isinstance(embedding_shards, list) or not embedding_shards:
        raise OneShotError('Completion needs actual persisted embedding shards')
    indices_seen, records, paths = [], [], set()
    for entry in embedding_shards:
        if not isinstance(entry, dict) or not _is_sha(entry.get('sha256')):
            raise OneShotError('Embedding shard lacks an independent SHA pin')
        path = _path(entry['path'])
        if path in paths:
            raise OneShotError('Repeated embedding shard path')
        paths.add(path)
        raw = _read(path)
        if hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise OneShotError('Embedding shard SHA mismatch')
        try:
            with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                if (set(archive.files) != {'embeddings', 'row_indices', 'binding_sha256'}
                        or archive['binding_sha256'].shape != ()
                        or str(archive['binding_sha256']) != digest):
                    raise OneShotError('Embedding shard binding or exact NPZ fields differ')
                vectors, indices = _validate_vectors(archive['embeddings'], archive['row_indices'], binding)
        except (OSError, ValueError, EOFError) as exc:
            raise OneShotError('Saved embedding shard is incomplete or invalid') from exc
        if (type(entry.get('row_count')) is not int or entry['row_count'] != len(vectors)
                or entry.get('row_indices') != indices.tolist()
                or type(entry.get('bytes')) is not int or entry['bytes'] != len(raw)):
            raise OneShotError('Embedding shard population/size metadata differs from actual bytes')
        indices_seen.extend(indices.tolist())
        records.append(dict(entry))
    if indices_seen != list(range(binding['expected_images'])):
        raise OneShotError('Saved Test coverage is missing, repeated, or out of order; never infer missing rows')
    return {'embedding_rows': len(indices_seen), 'embedding_dimensions': 128,
            'shard_count': len(records), 'shards': records, 'complete_ordered_test_coverage': True}


def complete_once(marker_path, binding, artifacts, embedding_shards):
    """Seal a completion receipt only after all persisted artifacts are verified."""
    digest = validate_binding(binding)
    shards = verify_shards(binding, embedding_shards)
    if (not isinstance(artifacts, dict) or not artifacts
            or any(not isinstance(k, str) or not k for k in artifacts)):
        raise OneShotError('Completion needs named result artifacts')
    files = {name: _artifact(path) for name, path in artifacts.items()}
    result = {'schema': SCHEMA, 'status': 'completed_from_single_saved_test_pass',
              'binding_sha256': digest, 'binding': binding, 'embedding_verification': shards,
              'artifacts': files, 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'inference_replay_allowed': False, 'recovery_mode': 'read_saved_artifacts_only'}
    _exclusive_json(marker_path, result)
    return result


def verify_completion(marker_path, binding):
    digest = validate_binding(binding)
    result = _read_json(marker_path)
    if (not isinstance(result, dict) or result.get('schema') != SCHEMA
            or result.get('status') != 'completed_from_single_saved_test_pass'
            or result.get('binding_sha256') != digest or result.get('binding') != binding
            or result.get('inference_replay_allowed') is not False
            or result.get('recovery_mode') != 'read_saved_artifacts_only'):
        raise OneShotError('Completion marker differs from frozen inputs')
    saved = result.get('embedding_verification', {})
    if verify_shards(binding, saved.get('shards')) != saved:
        raise OneShotError('Saved embedding verification differs')
    artifacts = result.get('artifacts')
    if not isinstance(artifacts, dict) or not artifacts:
        raise OneShotError('Completion has no result artifacts')
    for expected in artifacts.values():
        if not isinstance(expected, dict) or _artifact(expected['path']) != expected:
            raise OneShotError('Completed result artifact changed')
    return result
