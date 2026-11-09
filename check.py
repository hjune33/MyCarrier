import sqlite3
conn = sqlite3.connect("carriers.db")
cur = conn.cursor()

# 테이블 목록 보기
print(cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall())

# carriers 테이블의 칸 구조 보기
print(cur.execute("PRAGMA table_info(carriers)").fetchall())

conn.close()