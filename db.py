import sqlite3
conn = sqlite3.connect("carriers.db")
cur = conn.cursor()

cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        student_id INTEGER PRIMARY KEY AUTOINCREMENT,
        flight_no TEXT,
        created_at TEXT
        )
    """)

cur.execute("""
    CREATE TABLE IF NOT EXISTS carriers (
        carrier_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        embedding TEXT,
        created_at TEXT,
        FOREIGN KEY (user_id) REFERENCES users(user_id)
        )
    """)

conn.commit()
conn.close()