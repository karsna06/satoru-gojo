import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "face_recognition.db")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Enrolled persons table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS enrolled_persons (
        name TEXT PRIMARY KEY,
        image_path TEXT NOT NULL,
        embedding TEXT NOT NULL,
        enrolled_at TEXT NOT NULL
    )
    """)
    
    # Recognition history table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS recognition_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        confidence REAL NOT NULL,
        timestamp TEXT NOT NULL,
        image_path TEXT
    )
    """)
    
    # Settings table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """)
    
    # Insert default threshold settings if not present
    cursor.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('threshold', '0.363')")
    
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully at:", DB_PATH)
