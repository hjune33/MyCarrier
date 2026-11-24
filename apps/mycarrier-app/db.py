"""Versioned SQLite Gallery storage; preserve unversioned historical vectors."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import uuid

import numpy as np

DB_PATH = os.environ.get("MYCARRIER_DB_PATH", str(Path(__file__).resolve().with_name("carriers.db")))
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_MODEL_KEYS = ("model_version", "preprocessing_sha256", "dimension", "checkpoint_sha256",
               "base_weights_sha256", "base_config_sha256", "config_sha256", "model_state_sha256")


class StorageIntegrityError(ValueError):
    """Stored versioned data is corrupt and must not enter search."""


class GalleryChangedError(ValueError):
    """An outdated Gallery snapshot cannot authorize a search decision."""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _load(value):
    return json.loads(value, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def _text(value, name, maximum=200):
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > maximum or "\x00" in value:
        raise ValueError(f"Invalid {name}")
    return value.strip()


def _metadata(value):
    if (not isinstance(value, dict) or not isinstance(value.get("model_version"), str)
            or not value["model_version"].strip() or len(value["model_version"]) > 200
            or not isinstance(value.get("preprocessing_sha256"), str)
            or not _SHA.fullmatch(value["preprocessing_sha256"])
            or type(value.get("dimension")) is not int or value["dimension"] != 128):
        raise ValueError("A versioned 128-dimensional model and preprocessing SHA are required")
    for key in _MODEL_KEYS[3:]:
        if key in value and (not isinstance(value[key], str) or not _SHA.fullmatch(value[key])):
            raise ValueError("Invalid model artifact SHA")
    _json(value)
    return {key: value[key] for key in _MODEL_KEYS if key in value}


def _vector(value, dimension=128):
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype.kind not in "fiu":
        raise ValueError("Embedding must contain real numbers")
    vector = np.asarray(value, dtype=np.float32)
    if (vector.shape != (dimension,) or not np.isfinite(vector).all()
            or not math.isclose(float(np.linalg.norm(vector.astype(np.float64))), 1., abs_tol=2e-5, rel_tol=0)):
        raise ValueError("Embedding must be finite, normalized and have the expected dimension")
    return vector


def _checksum(vector):
    return hashlib.sha256(np.asarray(vector, dtype="<f4").tobytes()).hexdigest()


def _images(images_meta):
    from registration_policy import guided_images
    if (not isinstance(images_meta, (list, tuple))
            or len(images_meta) != 2 and not guided_images(images_meta)):
        raise ValueError("Two photos or a complete versioned five-view set are required")
    count = len(images_meta)
    if count == 5 and any('roi' not in image for image in images_meta):
        raise ValueError('All five guided photos need source-bound ROI metadata')
    for image in images_meta:
        if (not isinstance(image, dict) or any(not isinstance(image.get(key), str)
                or not _SHA.fullmatch(image[key]) for key in ("raw_sha256", "pixel_sha256"))):
            raise ValueError("Each registration image needs raw and RGB pixel SHA")
    if any(len({image[key] for image in images_meta}) != count for key in ("raw_sha256", "pixel_sha256")):
        raise ValueError("Registration images must not be byte or pixel duplicates")
    if any('roi' in image for image in images_meta):
        for image in images_meta:
            roi = image.get('roi')
            if (not isinstance(roi, dict) or roi.get('source_sha256') != image['raw_sha256']
                    or not isinstance(roi.get('policy_version'), str)
                    or not 1 <= len(roi['policy_version']) <= 100
                    or any(not isinstance(roi.get(key), str) or not _SHA.fullmatch(roi[key])
                           for key in ('policy_sha256', 'crop_pixel_sha256', 'input_pixel_sha256'))):
                raise ValueError('Registration ROI provenance is invalid')
            box = roi.get('box')
            if (not isinstance(box, list) or len(box) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
                    or not (0 <= box[0] < box[2] <= image.get('width', 0)
                            and 0 <= box[1] < box[3] <= image.get('height', 0))):
                raise ValueError('Registration ROI bounds are invalid')
        if any(len({image['roi'][key] for image in images_meta}) != count
               for key in ('crop_pixel_sha256', 'input_pixel_sha256')):
            raise ValueError('Registration crops are duplicates')
    _json(images_meta)
    return list(images_meta)


def get_conn():
    path = Path(DB_PATH).expanduser().absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


@contextmanager
def _transaction(write=False):
    conn = get_conn()
    try:
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def _revision(conn):
    row = conn.execute("SELECT value FROM service_metadata WHERE key='gallery_revision'").fetchone()
    if row is None or not str(row["value"]).isdigit():
        raise StorageIntegrityError("Gallery revision is missing or invalid")
    return int(row["value"])


def _advance(conn):
    revision = _revision(conn) + 1
    conn.execute("UPDATE service_metadata SET value=? WHERE key='gallery_revision'", (str(revision),))
    return revision


def _register_model(conn, metadata):
    identity = _metadata(metadata)
    row = conn.execute("SELECT identity_json FROM model_registry WHERE model_version=?", (metadata["model_version"],)).fetchone()
    if row is not None and _load(row["identity_json"]) != identity:
        raise StorageIntegrityError("Model version was reused with different operational artifacts")
    if row is None:
        conn.execute("INSERT INTO model_registry(model_version,identity_json,metadata_json,created_at) VALUES(?,?,?,?)",
                     (metadata["model_version"], _json(identity), _json(metadata), _now()))


def init_db(path=None, model_metadata=None):
    """Migrate without rewriting legacy rows and validate versioned records."""
    global DB_PATH
    if path is not None:
        DB_PATH = str(Path(path).expanduser().absolute())
    conn = get_conn()
    try:
        if conn.execute("PRAGMA user_version").fetchone()[0] > 3:
            raise StorageIntegrityError("Database schema is newer than this service")
        conn.execute("PRAGMA journal_mode=WAL")
    finally:
        conn.close()
    with _transaction(write=True) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS users(user_id INTEGER PRIMARY KEY AUTOINCREMENT,flight_no TEXT,created_at TEXT)")
        conn.execute("""CREATE TABLE IF NOT EXISTS carriers(
            carrier_id INTEGER PRIMARY KEY AUTOINCREMENT,user_id INTEGER,embedding TEXT,thumbnail TEXT,created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(user_id))""")
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(carriers)")}
        additions = {"thumbnail":"TEXT", "color_name":"TEXT", "color_hex":"TEXT", "model_version":"TEXT",
                     "preprocessing_sha256":"TEXT", "dimension":"INTEGER", "image_count":"INTEGER",
                     "image_meta_json":"TEXT", "display_name":"TEXT", "prototype_sha256":"TEXT",
                     "different_angles_confirmed":"INTEGER", "registered_gallery_version":"INTEGER"}
        for name, kind in additions.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE carriers ADD COLUMN {name} {kind}")
        conn.execute("CREATE TABLE IF NOT EXISTS service_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        conn.execute("INSERT OR IGNORE INTO service_metadata VALUES('gallery_revision','0')")
        conn.execute("""CREATE TABLE IF NOT EXISTS model_registry(
            model_version TEXT PRIMARY KEY,identity_json TEXT NOT NULL,metadata_json TEXT NOT NULL,created_at TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS search_decisions(
            search_id TEXT PRIMARY KEY,top1_id INTEGER,target_carrier_id INTEGER,accepted INTEGER NOT NULL,
            model_version TEXT NOT NULL,gallery_version INTEGER NOT NULL,notification_recommended INTEGER NOT NULL,
            reason TEXT NOT NULL,similarity REAL,created_at TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS carrier_photos(
            carrier_id INTEGER NOT NULL REFERENCES carriers(carrier_id) ON DELETE CASCADE,
            view TEXT NOT NULL,raw_sha256 TEXT NOT NULL,content BLOB NOT NULL,
            PRIMARY KEY(carrier_id,view))""")
        conn.execute("PRAGMA user_version=3")
        if model_metadata is not None:
            _register_model(conn, model_metadata)
        rows = conn.execute("SELECT c.*,u.flight_no FROM carriers c LEFT JOIN users u ON u.user_id=c.user_id").fetchall()
        registry = _registry(conn)
        for row in rows:
            _record(row, _revision(conn), model_metadata, registry, False)
        return {"database_path":str(Path(DB_PATH).absolute()), "gallery_version":_revision(conn),
                "carriers":len(rows), "schema_version":3}


def _registry(conn):
    result = {}
    for row in conn.execute("SELECT model_version,identity_json FROM model_registry"):
        try:
            identity = _load(row["identity_json"])
            if _metadata(identity) != identity or identity["model_version"] != row["model_version"]:
                raise ValueError("Model registry identity differs")
        except (ValueError, TypeError, KeyError) as exc:
            raise StorageIntegrityError("Model registry is corrupt") from exc
        result[row["model_version"]] = identity
    return result


def _record(row, revision, model_metadata, registry, include_embeddings):
    keys = ("carrier_id","user_id","flight_no","thumbnail","color_name","color_hex","created_at",
            "model_version","preprocessing_sha256","dimension","image_count","display_name","prototype_sha256","registered_gallery_version")
    result = {key:row[key] for key in keys}
    result["gallery_version"] = revision
    version = row["model_version"]
    try:
        embedding = _load(row["embedding"])
    except (TypeError, ValueError):
        if version:
            raise StorageIntegrityError("Versioned embedding JSON is corrupt")
        embedding = None
    if not version:
        result.update(compatible_model=False,status="legacy_model_unknown",image_metadata=[],different_angles_confirmed=False,
                      live_compatible=False)
        if include_embeddings:
            result["embedding"] = embedding
        return result
    try:
        vector = _vector(embedding)
        image_meta = _images(_load(row["image_meta_json"]))
        registered = registry.get(version)
        if (registered is None or row["preprocessing_sha256"] != registered["preprocessing_sha256"]
                or row["dimension"] != 128 or row["image_count"] != len(image_meta)
                or row["different_angles_confirmed"] != 1 or row["prototype_sha256"] != _checksum(vector)
                or type(row["registered_gallery_version"]) is not int
                or not 1 <= row["registered_gallery_version"] <= revision):
            raise ValueError("Stored carrier identity, image count or checksum differs")
    except (TypeError, ValueError, KeyError) as exc:
        raise StorageIntegrityError("Versioned carrier record failed integrity verification") from exc
    compatible = None if model_metadata is None else registered == _metadata(model_metadata)
    result.update(compatible_model=compatible,status="ready" if compatible is not False else "incompatible_model",
                  image_metadata=image_meta,different_angles_confirmed=True)
    from registration_policy import gallery_compatible
    result['live_compatible'] = compatible is True and gallery_compatible(result)
    if include_embeddings:
        result["embedding"] = vector.tolist()
    return result


def register_carrier_record(flight_no, embedding, model_metadata, images_meta, *, display_name="", thumbnail=None,
                            color_name=None, color_hex=None, different_angles_confirmed=True, original_photos=None):
    """User, carrier, model registration and Gallery revision commit together."""
    identity = _metadata(model_metadata)
    vector = _vector(embedding)
    images_meta = _images(images_meta)
    if len(images_meta) == 5:
        if (not isinstance(original_photos, (list, tuple)) or len(original_photos) != 5
                or any(not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != image['raw_sha256']
                       for raw, image in zip(original_photos, images_meta))):
            raise ValueError('All five original photos must match their recorded SHA')
    elif original_photos is not None:
        raise ValueError('Original photo persistence is reserved for the guided five-view contract')
    if different_angles_confirmed is not True:
        raise ValueError("Two different angles must be explicitly confirmed")
    flight_no = _text(flight_no,"flight_no",32) or None
    display_name = _text(display_name,"display_name",100) or ""
    color_name = _text(color_name,"color_name",50)
    color_hex = _text(color_hex,"color_hex",20)
    thumbnail = _text(thumbnail,"thumbnail",2_000_000)
    with _transaction(write=True) as conn:
        _register_model(conn,model_metadata)
        user = conn.execute("INSERT INTO users(flight_no,created_at) VALUES(?,?)",(flight_no,_now())).lastrowid
        revision = _advance(conn)
        carrier = conn.execute("""INSERT INTO carriers(user_id,embedding,thumbnail,color_name,color_hex,created_at,
            model_version,preprocessing_sha256,dimension,image_count,image_meta_json,display_name,prototype_sha256,
            different_angles_confirmed,registered_gallery_version) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (user,_json(vector.tolist()),thumbnail,color_name,color_hex,_now(),identity["model_version"],
             identity["preprocessing_sha256"],128,len(images_meta),_json(images_meta),display_name,_checksum(vector),1,revision)).lastrowid
        if original_photos is not None:
            conn.executemany('INSERT INTO carrier_photos(carrier_id,view,raw_sha256,content) VALUES(?,?,?,?)',
                [(carrier, image['view'], image['raw_sha256'], raw)
                 for image, raw in zip(images_meta, original_photos)])
        row = conn.execute("SELECT c.*,u.flight_no FROM carriers c JOIN users u ON u.user_id=c.user_id WHERE carrier_id=?",(carrier,)).fetchone()
        return _record(row,revision,model_metadata,_registry(conn),True)


def get_carriers(model_metadata=None, include_embeddings=True):
    with _transaction() as conn:
        revision = _revision(conn)
        registry = _registry(conn)
        rows = conn.execute("SELECT c.*,u.flight_no FROM carriers c LEFT JOIN users u ON u.user_id=c.user_id ORDER BY carrier_id DESC").fetchall()
        return [_record(row,revision,model_metadata,registry,include_embeddings) for row in rows]


def get_carrier(carrier_id, model_metadata=None, include_embeddings=True):
    with _transaction() as conn:
        row = conn.execute("SELECT c.*,u.flight_no FROM carriers c LEFT JOIN users u ON u.user_id=c.user_id WHERE carrier_id=?",(carrier_id,)).fetchone()
        return _record(row,_revision(conn),model_metadata,_registry(conn),include_embeddings) if row else None


def get_carrier_photo(carrier_id, view, *, include_metadata=False):
    from registration_policy import VIEWS
    if view not in VIEWS:
        return None
    with _transaction() as conn:
        row = conn.execute('SELECT p.content,p.raw_sha256,c.image_meta_json FROM carrier_photos p '
                           'JOIN carriers c ON c.carrier_id=p.carrier_id WHERE p.carrier_id=? AND p.view=?',
                           (carrier_id, view)).fetchone()
        if row is None:
            return None
        meta = _images(_load(row['image_meta_json']))
        image = next((image for image in meta if image.get('view') == view), {})
        expected = image.get('raw_sha256')
        if expected != row['raw_sha256'] or hashlib.sha256(row['content']).hexdigest() != expected:
            raise StorageIntegrityError('Saved registration photo failed SHA verification')
        return {'data':row['content'],'format':image.get('format')} if include_metadata else row['content']


def get_gallery_snapshot(model_metadata):
    _metadata(model_metadata)
    with _transaction() as conn:
        revision = _revision(conn)
        registry = _registry(conn)
        rows = conn.execute("SELECT c.*,u.flight_no FROM carriers c LEFT JOIN users u ON u.user_id=c.user_id ORDER BY carrier_id").fetchall()
        records = [_record(row,revision,model_metadata,registry,True) for row in rows]
        return {"gallery_version":revision,"model_version":model_metadata["model_version"],
                "carriers":[row for row in records if row["compatible_model"] is True],
                "excluded_carriers":[{"carrier_id":row["carrier_id"],"reason":row["status"]} for row in records if row["compatible_model"] is not True]}


def gallery_version():
    with _transaction() as conn:
        return _revision(conn)


def delete_carrier(carrier_id):
    with _transaction(write=True) as conn:
        count = conn.execute("DELETE FROM carriers WHERE carrier_id=?",(carrier_id,)).rowcount
        if count:
            _advance(conn)
        return count


def delete_all_carriers():
    with _transaction(write=True) as conn:
        count = conn.execute("DELETE FROM carriers").rowcount
        if count:
            _advance(conn)
        return count


def count_carriers():
    with _transaction() as conn:
        return conn.execute("SELECT COUNT(*) FROM carriers").fetchone()[0]


def save_user(flight_no):
    """Historical helper retained; new registration uses one atomic transaction."""
    with _transaction(write=True) as conn:
        return conn.execute("INSERT INTO users(flight_no,created_at) VALUES(?,?)",(_text(flight_no,"flight_no",32),_now())).lastrowid


def save_carrier(user_id, embedding, thumbnail=None, color_name=None, color_hex=None):
    """Historical callers remain explicitly unversioned and non-searchable."""
    raw = np.asarray(embedding)
    if raw.ndim != 1 or not raw.size or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Legacy embedding must be a finite nonempty vector")
    with _transaction(write=True) as conn:
        cid = conn.execute("INSERT INTO carriers(user_id,embedding,thumbnail,color_name,color_hex,created_at,dimension) VALUES(?,?,?,?,?,?,?)",
                           (user_id,_json(raw.astype(float).tolist()),thumbnail,color_name,color_hex,_now(),len(raw))).lastrowid
        _advance(conn)
        return cid


def get_user(user_id):
    with _transaction() as conn:
        row = conn.execute("SELECT user_id,flight_no,created_at FROM users WHERE user_id=?",(user_id,)).fetchone()
        return dict(row) if row else None


def get_user_by_carrier(carrier_id):
    with _transaction() as conn:
        row = conn.execute("SELECT u.user_id,u.flight_no FROM carriers c JOIN users u ON u.user_id=c.user_id WHERE c.carrier_id=?",(carrier_id,)).fetchone()
        return dict(row) if row else None


def store_search_decision(top1_id, accepted, model_version, gallery_version, notification_recommended, reason, *,
                           similarity=None, target_carrier_id=None):
    if (type(accepted) is not bool or type(notification_recommended) is not bool
            or type(gallery_version) is not int or gallery_version < 0
            or not isinstance(model_version,str) or not model_version or not isinstance(reason,str) or not reason
            or (top1_id is not None and (type(top1_id) is not int or top1_id < 1))
            or (target_carrier_id is not None and (type(target_carrier_id) is not int or target_carrier_id < 1))
            or (similarity is not None and (isinstance(similarity,bool) or not isinstance(similarity,(int,float,np.floating))
                or not math.isfinite(similarity) or not -1 <= similarity <= 1))
            or (accepted and (top1_id is None or similarity is None))
            or (notification_recommended and (not accepted or (target_carrier_id is not None and target_carrier_id != top1_id)))):
        raise ValueError("Invalid server search decision")
    with _transaction(write=True) as conn:
        if _revision(conn) != gallery_version:
            raise GalleryChangedError("Gallery changed during search; discard this decision")
        if top1_id is not None:
            row = conn.execute("SELECT model_version FROM carriers WHERE carrier_id=?",(top1_id,)).fetchone()
            if row is None or row["model_version"] != model_version:
                raise GalleryChangedError("Search candidate was removed or uses another model")
        search_id = uuid.uuid4().hex
        conn.execute("""INSERT INTO search_decisions(search_id,top1_id,target_carrier_id,accepted,model_version,
            gallery_version,notification_recommended,reason,similarity,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (search_id,top1_id,target_carrier_id,int(accepted),model_version,gallery_version,
             int(notification_recommended),reason,similarity,_now()))
        return search_id


def get_search_decision(search_id, model_metadata=None):
    # A persisted decision records the model used at search time, not the model
    # currently serving /notify. Missing active metadata is conservatively stale.
    active_identity = _metadata(model_metadata) if model_metadata is not None else None
    with _transaction() as conn:
        row = conn.execute("SELECT * FROM search_decisions WHERE search_id=?",(search_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        current = _revision(conn)
        exists = True
        if result["top1_id"] is not None:
            carrier = conn.execute("SELECT model_version FROM carriers WHERE carrier_id=?",(result["top1_id"],)).fetchone()
            exists = carrier is not None and carrier["model_version"] == result["model_version"]
        registry = _registry(conn)
        model_matches = (active_identity is not None
                         and result["model_version"] == active_identity["model_version"]
                         and registry.get(result["model_version"]) == active_identity)
        gallery_stale = current != result["gallery_version"] or not exists
        stale = gallery_stale or not model_matches
        result.update(accepted=bool(result["accepted"]),original_notification_recommended=bool(result["notification_recommended"]),
                      notification_recommended=bool(result["notification_recommended"]) and not stale,
                      current_gallery_version=current,
                      current_model_version=active_identity["model_version"] if active_identity is not None else None,
                      is_stale=stale,is_model_stale=not model_matches,is_gallery_stale=gallery_stale,
                      stale_reason="model_changed" if not model_matches else "gallery_changed" if gallery_stale else None,
                      push_sent=False)
        return result


if __name__ == "__main__":
    print(init_db())
