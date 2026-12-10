"""
db.py — SQLite 데이터베이스 (users, carriers)
- 임베딩(float 배열)은 JSON 문자열로 저장
- thumbnail: 등록 캐리어 대표 이미지(작게) base64 data URL → 앱에서 색/모양 확인용
"""
import sqlite3
import json
import hashlib
import os
from datetime import datetime

DB_PATH = "carriers.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            flight_no  TEXT,
            created_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS carriers (
            carrier_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER,
            embedding  TEXT,
            thumbnail  TEXT,
            created_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS notifications (
            noti_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            carrier_id INTEGER,
            similarity REAL,
            confidence TEXT,
            created_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS accounts (
            account_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT UNIQUE,
            password_hash TEXT,
            created_at    TEXT
        )
    """)
    # 기존 DB 마이그레이션: 없는 컬럼 자동 추가 (데이터 유지)
    cols = [r[1] for r in cur.execute("PRAGMA table_info(carriers)").fetchall()]
    for col in ["thumbnail", "color_name", "color_hex"]:
        if col not in cols:
            cur.execute(f"ALTER TABLE carriers ADD COLUMN {col} TEXT")
    if "account_id" not in cols:
        cur.execute("ALTER TABLE carriers ADD COLUMN account_id INTEGER")
    conn.commit()
    conn.close()


def save_user(flight_no):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("INSERT INTO users (flight_no, created_at) VALUES (?, ?)",
                (flight_no, datetime.now().isoformat()))
    conn.commit()
    uid = cur.lastrowid
    conn.close()
    return uid


def save_carrier(user_id, embedding, thumbnail=None, color_name=None, color_hex=None, account_id=None):
    emb_list = list(map(float, embedding))
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO carriers (user_id, embedding, thumbnail, color_name, color_hex, account_id, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (user_id, json.dumps(emb_list), thumbnail, color_name, color_hex, account_id,
         datetime.now().isoformat()))
    conn.commit()
    cid = cur.lastrowid
    conn.close()
    return cid


def get_carriers(account_id=None):
    """등록된 캐리어 목록. account_id 주면 그 유저 것만."""
    conn = get_conn()
    cur = conn.cursor()
    if account_id is None:
        cur.execute(
            "SELECT carrier_id, user_id, embedding, thumbnail, color_name, color_hex, created_at "
            "FROM carriers ORDER BY carrier_id DESC")
    else:
        cur.execute(
            "SELECT carrier_id, user_id, embedding, thumbnail, color_name, color_hex, created_at "
            "FROM carriers WHERE account_id = ? ORDER BY carrier_id DESC", (account_id,))
    rows = cur.fetchall()
    conn.close()
    return [{
        "carrier_id": r["carrier_id"],
        "user_id": r["user_id"],
        "embedding": json.loads(r["embedding"]),
        "thumbnail": r["thumbnail"],
        "color_name": r["color_name"],
        "color_hex": r["color_hex"],
        "created_at": r["created_at"],
    } for r in rows]


# ---------- 알림 ----------
def save_notification(carrier_id, similarity, confidence):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO notifications (carrier_id, similarity, confidence, created_at) "
        "VALUES (?, ?, ?, ?)",
        (carrier_id, float(similarity), confidence, datetime.now().isoformat()))
    conn.commit()
    nid = cur.lastrowid
    conn.close()
    return nid


def get_notifications():
    """알림 목록 (최신순). 캐리어 썸네일·색상도 함께."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT n.noti_id, n.carrier_id, n.similarity, n.confidence, n.created_at,
               c.thumbnail, c.color_name, c.color_hex
        FROM notifications n
        LEFT JOIN carriers c ON n.carrier_id = c.carrier_id
        ORDER BY n.noti_id DESC
    """)
    rows = cur.fetchall()
    conn.close()
    return [{
        "noti_id": r["noti_id"],
        "carrier_id": r["carrier_id"],
        "similarity": r["similarity"],
        "confidence": r["confidence"],
        "created_at": r["created_at"],
        "thumbnail": r["thumbnail"],
        "color_name": r["color_name"],
        "color_hex": r["color_hex"],
    } for r in rows]


def delete_all_notifications():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM notifications")
    conn.commit()
    conn.close()


def delete_carrier(carrier_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM carriers WHERE carrier_id = ?", (carrier_id,))
    conn.commit()
    n = cur.rowcount
    conn.close()
    return n


def delete_all_carriers():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM carriers")
    conn.commit()
    conn.close()


def count_carriers():
    conn = get_conn()
    cur = conn.cursor()
    n = cur.execute("SELECT COUNT(*) FROM carriers").fetchone()[0]
    conn.close()
    return n


def get_user(user_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT user_id, flight_no, created_at FROM users WHERE user_id = ?", (user_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_carrier(carrier_id):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT u.user_id, u.flight_no
        FROM carriers c JOIN users u ON c.user_id = u.user_id
        WHERE c.carrier_id = ?
    """, (carrier_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def _hash_pw(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 100000).hex()


def create_account(username, password):
    conn = get_conn()
    cur = conn.cursor()
    exists = cur.execute("SELECT account_id FROM accounts WHERE username = ?", (username,)).fetchone()
    if exists:
        conn.close()
        return None
    salt = os.urandom(8).hex()
    ph = salt + "$" + _hash_pw(password, salt)
    cur.execute("INSERT INTO accounts (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, ph, datetime.now().isoformat()))
    conn.commit()
    aid = cur.lastrowid
    conn.close()
    return aid


def verify_account(username, password):
    conn = get_conn()
    cur = conn.cursor()
    row = cur.execute("SELECT account_id, password_hash FROM accounts WHERE username = ?", (username,)).fetchone()
    conn.close()
    if not row:
        return None
    salt, h = row["password_hash"].split("$", 1)
    if _hash_pw(password, salt) == h:
        return row["account_id"]
    return None


if __name__ == "__main__":
    init_db()
    print("DB 초기화 완료 →", DB_PATH)
