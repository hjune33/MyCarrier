"""Small persistent live-demo sessions and idempotent notification events.

This sidecar database contains neither photographs nor embedding vectors.  Its
schema does not change the legacy Gallery schema.  A publisher reconnects to a
new segment, while the session's notification uniqueness survives reconnects.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import time
import uuid


class LiveStateError(ValueError):
    def __init__(self, message, *, reason='live_state_changed', status=409):
        super().__init__(message)
        self.reason, self.status = reason, status


def _now():
    return datetime.now(timezone.utc).isoformat()


def _hash(token):
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def model_identity(metadata):
    keys = ('model_version', 'preprocessing_sha256', 'dimension',
            'checkpoint_sha256', 'base_weights_sha256', 'model_state_sha256')
    value = {key: metadata[key] for key in keys if key in metadata}
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class LiveStore:
    TICKET_SECONDS = 2.0
    PUBLISHER_LEASE_SECONDS = 30.0

    def __init__(self, path, *, clock=time.monotonic, wall_clock=time.time):
        self.path = str(Path(path).expanduser().absolute())
        self.clock = clock
        self.wall_clock = wall_clock
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute('PRAGMA journal_mode=WAL')
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS live_sessions(
                    session_id TEXT PRIMARY KEY, publisher TEXT NOT NULL,
                    status TEXT NOT NULL, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL, segment_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL DEFAULT -1,
                    ticket_hash TEXT, ticket_expires REAL,
                    in_flight INTEGER NOT NULL DEFAULT 0,
                    publisher_lease_expires REAL NOT NULL DEFAULT 0,
                    last_received REAL);
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_live_camera
                    ON live_sessions(status) WHERE status='active';
                CREATE TABLE IF NOT EXISTS live_events(
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL, carrier_id INTEGER NOT NULL,
                    gallery_version INTEGER NOT NULL,
                    roi_policy_sha256 TEXT NOT NULL,
                    model_identity_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    UNIQUE(session_id, carrier_id, gallery_version,
                           roi_policy_sha256, model_identity_sha256));
                CREATE TABLE IF NOT EXISTS live_notification_keys(
                    session_id TEXT NOT NULL, carrier_id INTEGER NOT NULL,
                    PRIMARY KEY(session_id, carrier_id));
                INSERT OR IGNORE INTO live_notification_keys(session_id,carrier_id)
                    SELECT session_id,carrier_id FROM live_events;
            ''')
            columns = {row['name'] for row in conn.execute('PRAGMA table_info(live_sessions)')}
            if 'publisher_lease_expires' not in columns:
                conn.execute('ALTER TABLE live_sessions ADD COLUMN publisher_lease_expires '
                             'REAL NOT NULL DEFAULT 0')
            if 'last_received' not in columns:
                conn.execute('ALTER TABLE live_sessions ADD COLUMN last_received REAL')
            # Monotonic deadlines and in-memory Track evidence never survive a
            # process boundary. Explicit resume is required after startup.
            conn.execute('UPDATE live_sessions SET ticket_hash=NULL, '
                         'ticket_expires=NULL,in_flight=0,last_received=NULL')

    @contextmanager
    def _connection(self, *, write=False, gallery_path=None):
        conn = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA busy_timeout=5000')
        try:
            if gallery_path is not None:
                conn.execute('ATTACH DATABASE ? AS gallery',
                             (str(Path(gallery_path).absolute()),))
            if write:
                conn.execute('BEGIN IMMEDIATE')
            yield conn
            if write:
                conn.commit()
        except BaseException:
            if write:
                conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row(conn, session_id):
        row = conn.execute('SELECT * FROM live_sessions WHERE session_id=?',
                           (session_id,)).fetchone()
        if row is None:
            raise LiveStateError('촬영 세션이 없습니다.', reason='session_not_found', status=404)
        return row

    @staticmethod
    def _publisher(row, publisher):
        if row['publisher'] != publisher:
            raise LiveStateError('이 브라우저는 촬영 세션을 제어할 수 없습니다.',
                                 reason='publisher_mismatch', status=403)
        if row['status'] != 'active':
            raise LiveStateError('종료된 촬영 세션입니다.', reason='session_ended')

    def _public(self, row, publisher=None):
        return {key: row[key] for key in
                ('session_id', 'status', 'created_at', 'segment_id', 'sequence')} | {
                    'can_publish': publisher is not None and row['publisher'] == publisher,
                    'publisher_lease_expired': self.wall_clock() > row['publisher_lease_expires']}

    def _rotate(self, conn, session_id, *, segment_id=None):
        token = secrets.token_urlsafe(32)
        now = self.clock()
        if segment_id is None:
            conn.execute('UPDATE live_sessions SET ticket_hash=?,ticket_expires=?,'
                         'in_flight=0,updated_at=?,publisher_lease_expires=? WHERE session_id=?',
                         (_hash(token), now + self.TICKET_SECONDS, _now(),
                          self.wall_clock() + self.PUBLISHER_LEASE_SECONDS, session_id))
        else:
            conn.execute('UPDATE live_sessions SET segment_id=?,sequence=-1,'
                         'ticket_hash=?,ticket_expires=?,in_flight=0,updated_at=?,'
                         'publisher_lease_expires=?,last_received=NULL '
                         'WHERE session_id=?',
                         (segment_id, _hash(token), now + self.TICKET_SECONDS, _now(),
                          self.wall_clock() + self.PUBLISHER_LEASE_SECONDS, session_id))
        row = self._row(conn, session_id)
        return self._public(row, row['publisher']) | {
            'success': True, 'ticket': token, 'next_ticket': token,
            'ticket_ttl_seconds': self.TICKET_SECONDS, 'sample_fps': 2,
            'max_detections': 4}

    def create(self, publisher):
        if not isinstance(publisher, str) or not publisher:
            raise ValueError('Publisher identity is required')
        with self._connection(write=True) as conn:
            # Only an explicit new-camera request retires an abandoned lease.
            # Brief reconnects can still resume the same session and dedupe key.
            conn.execute("UPDATE live_sessions SET status='ended',ticket_hash=NULL,"
                         'ticket_expires=NULL,in_flight=0,updated_at=? '
                         "WHERE status='active' AND publisher_lease_expires<?",
                         (_now(), self.wall_clock()))
            active = conn.execute("SELECT session_id FROM live_sessions WHERE status='active'").fetchone()
            if active:
                raise LiveStateError('이미 촬영 중입니다. 기존 세션을 재개하거나 종료해주세요.',
                                     reason='camera_already_active')
            session_id, segment_id = uuid.uuid4().hex, uuid.uuid4().hex
            now = _now()
            conn.execute('INSERT INTO live_sessions(session_id,publisher,status,created_at,'
                         'updated_at,segment_id) VALUES(?,?,?,?,?,?)',
                         (session_id, publisher, 'active', now, now, segment_id))
            return self._rotate(conn, session_id)

    def list_sessions(self, publisher=None):
        with self._connection() as conn:
            rows = conn.execute('SELECT * FROM live_sessions ORDER BY created_at DESC LIMIT 50').fetchall()
            return [self._public(row, publisher) for row in rows]

    def session(self, session_id):
        with self._connection() as conn:
            return self._public(self._row(conn, session_id))

    def resume(self, session_id, publisher):
        with self._connection(write=True) as conn:
            row = self._row(conn, session_id)
            self._publisher(row, publisher)
            return self._rotate(conn, session_id, segment_id=uuid.uuid4().hex)

    def end(self, session_id, publisher):
        with self._connection(write=True) as conn:
            row = self._row(conn, session_id)
            self._publisher(row, publisher)
            conn.execute("UPDATE live_sessions SET status='ended',ticket_hash=NULL,"
                         'ticket_expires=NULL,in_flight=0,updated_at=? WHERE session_id=?',
                         (_now(), session_id))
            return {'success': True, 'session_id': session_id, 'status': 'ended'}

    def begin_frame(self, session_id, publisher, segment_id, sequence, ticket):
        if type(sequence) is not int or sequence < 0:
            raise LiveStateError('프레임 순번이 올바르지 않습니다.', reason='invalid_sequence', status=422)
        if not isinstance(ticket, str) or not 16 <= len(ticket) <= 128:
            raise LiveStateError('프레임 토큰이 올바르지 않습니다.', reason='invalid_frame_ticket')
        with self._connection(write=True) as conn:
            row = self._row(conn, session_id)
            self._publisher(row, publisher)
            if row['segment_id'] != segment_id:
                raise LiveStateError('이전 촬영 구간의 프레임입니다.', reason='segment_changed')
            if row['in_flight']:
                raise LiveStateError('이전 프레임 처리 중입니다.', reason='frame_in_flight', status=429)
            if sequence <= row['sequence']:
                raise LiveStateError('중복되거나 역순인 프레임입니다.', reason='stale_sequence')
            if row['ticket_expires'] is None or self.clock() > row['ticket_expires']:
                raise LiveStateError('프레임 유효 시간이 지났습니다. 촬영을 재개해주세요.', reason='frame_expired')
            if not row['ticket_hash'] or not secrets.compare_digest(row['ticket_hash'], _hash(ticket)):
                raise LiveStateError('이미 사용했거나 잘못된 프레임 토큰입니다.', reason='invalid_frame_ticket')
            if row['last_received'] is not None and self.clock() - row['last_received'] < .5:
                raise LiveStateError('촬영 전송 간격을 잠시 기다려주세요.', reason='frame_rate_limit', status=429)
            conn.execute('UPDATE live_sessions SET sequence=?,in_flight=1,ticket_hash=NULL,'
                         'last_received=?,publisher_lease_expires=? WHERE session_id=?',
                         (sequence, self.clock(), self.wall_clock() + self.PUBLISHER_LEASE_SECONDS,
                          session_id))
            return {'session_id': session_id, 'segment_id': segment_id, 'sequence': sequence,
                    'deadline': row['ticket_expires'], 'received_at': self.clock()}

    def abort_frame(self, claim):
        with self._connection(write=True) as conn:
            conn.execute('UPDATE live_sessions SET in_flight=0,ticket_hash=NULL '
                         'WHERE session_id=? AND segment_id=? AND sequence=?',
                         (claim['session_id'], claim['segment_id'], claim['sequence']))

    def finish_frame(self, claim, candidates, *, gallery_path, gallery_version):
        """Hold the Gallery writer lock while checking its revision and storing.

        Both files are on this Mac. ATTACH + BEGIN IMMEDIATE prevents a Gallery
        mutation between the revision check and the notification commit.
        """
        with self._connection(write=True, gallery_path=gallery_path) as conn:
            row = self._row(conn, claim['session_id'])
            if (row['status'] != 'active' or row['segment_id'] != claim['segment_id']
                    or row['sequence'] != claim['sequence'] or not row['in_flight']):
                raise LiveStateError('촬영 상태가 변경됐습니다.', reason='segment_changed')
            if self.clock() > claim['deadline']:
                raise LiveStateError('처리 결과가 너무 오래되었습니다.', reason='frame_expired')
            revision = conn.execute("SELECT value FROM gallery.service_metadata WHERE key='gallery_revision'").fetchone()
            if revision is None or int(revision[0]) != gallery_version:
                raise LiveStateError('등록 목록이 바뀌었습니다.', reason='gallery_changed')
            emitted = []
            for candidate in candidates:
                current = conn.execute('SELECT model_version FROM gallery.carriers WHERE carrier_id=?',
                                       (candidate['carrier_id'],)).fetchone()
                if current is None or current[0] != candidate['model_version']:
                    raise LiveStateError('등록 캐리어가 바뀌었습니다.', reason='gallery_changed')
                # Revisions remain part of evidence provenance and stale-event
                # checks, but never grant a second alert for the same suitcase
                # in this monitoring session. Claim and event commit together.
                claimed = conn.execute('INSERT OR IGNORE INTO live_notification_keys('
                    'session_id,carrier_id) VALUES(?,?)',
                    (claim['session_id'], candidate['carrier_id']))
                if not claimed.rowcount:
                    continue
                payload = dict(candidate) | {'session_id': claim['session_id'],
                    'segment_id': claim['segment_id'], 'created_at': _now(),
                    'push_sent': False, 'development_only': True,
                    'similarity_is_probability': False}
                cursor = conn.execute('INSERT OR IGNORE INTO live_events(session_id,carrier_id,'
                    'gallery_version,roi_policy_sha256,model_identity_sha256,payload_json,created_at) '
                    'VALUES(?,?,?,?,?,?,?)', (claim['session_id'], payload['carrier_id'],
                    gallery_version, payload['roi_policy_sha256'], payload['model_identity_sha256'],
                    json.dumps(payload, ensure_ascii=False, allow_nan=False), payload['created_at']))
                if cursor.rowcount:
                    emitted.append(payload | {'event_id': cursor.lastrowid, 'is_stale': False,
                                               'replayed': False})
            return self._rotate(conn, claim['session_id']) | {'events': emitted}

    def events(self, session_id, *, after=0, carrier_id=None, limit=100):
        with self._connection() as conn:
            self._row(conn, session_id)
            params = [session_id, after]
            predicate = 'session_id=? AND event_id>?'
            if carrier_id is not None:
                predicate += ' AND carrier_id=?'
                params.append(carrier_id)
            params.append(limit)
            rows = conn.execute('SELECT event_id,payload_json FROM live_events WHERE '
                                + predicate + ' ORDER BY event_id LIMIT ?', params).fetchall()
            return [json.loads(row['payload_json']) | {'event_id': row['event_id']} for row in rows]

    def latest_event_id(self, session_id):
        with self._connection() as conn:
            row = conn.execute('SELECT MAX(event_id) FROM live_events WHERE session_id=?',
                               (session_id,)).fetchone()
            return int(row[0] or 0)
