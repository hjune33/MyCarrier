"""
db.py — SQLite 데이터베이스 (users, carriers)
- 임베딩(768차원 float)은 JSON 문자열로 저장 (json.dumps) → 꺼낼 때 json.loads로 복원
- 나중에 PostgreSQL로 옮길 땐 이 파일만 바꾸면 됨 (호출부는 그대로)
"""
import sqlite3
import json
from datetime import datetime

DB_PATH = "carriers.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # 결과를 dict처럼 쓰기
    return conn


def init_db():
    """테이블 생성 (앱 시작 시 1회 호출)"""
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
            created_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
    """)
    conn.commit()
    conn.close()


def save_user(flight_no):
    """사용자 등록 → user_id 반환"""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO users (flight_no, created_at) VALUES (?, ?)",
        (flight_no, datetime.now().isoformat()),
    )
    conn.commit()
    user_id = cur.lastrowid
    conn.close()
    return user_id


def save_carrier(user_id, embedding):
    """캐리어 등록 → carrier_id 반환
    embedding: 길이 768짜리 float 리스트(또는 numpy 배열)
    """
    emb_list = list(map(float, embedding))        # numpy여도 안전하게 float 리스트로
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO carriers (user_id, embedding, created_at) VALUES (?, ?, ?)",
        (user_id, json.dumps(emb_list), datetime.now().isoformat()),
    )
    conn.commit()
    carrier_id = cur.lastrowid
    conn.close()
    return carrier_id


def get_carriers():
    """등록된 모든 캐리어 반환 (매칭용 갤러리)
    반환: [{carrier_id, user_id, embedding(768 float 리스트)}, ...]
    """
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT carrier_id, user_id, embedding FROM carriers")
    rows = cur.fetchall()
    conn.close()
    return [
        {
            "carrier_id": r["carrier_id"],
            "user_id": r["user_id"],
            "embedding": json.loads(r["embedding"]),
        }
        for r in rows
    ]


def get_user(user_id):
    """user_id로 사용자 정보 조회 (알림 발송 시 편명 등 확인용)"""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT user_id, flight_no, created_at FROM users WHERE user_id = ?", (user_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_carrier(carrier_id):
    """carrier_id로 주인(user) 조회 (알림 발송용)"""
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


if __name__ == "__main__":
    init_db()
    print("DB 초기화 완료 →", DB_PATH)
