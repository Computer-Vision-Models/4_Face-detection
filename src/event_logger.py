import sqlite3
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np


class EventLogger:
    def __init__(
        self,
        db_path: str = "data/events.db",
        snapshot_dir: str = "data/snapshots",
        cooldown_seconds: float = 10.0,
    ):
        self.db_path = Path(db_path)
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = cooldown_seconds

        # Tracks last logged time per (camera_id, person_name)
        self._last_logged: dict[tuple[str, str], float] = {}
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_search ON events (person_name, timestamp)"
            )

    def log_detection(
        self,
        frame: np.ndarray,
        person_name: str,
        category: str,
        camera_id: str,
        confidence: float,
    ) -> bool:
        """Logs a detection and saves a snapshot if outside the cooldown window."""
        now = time.time()
        key = (camera_id, person_name)

        if now - self._last_logged.get(key, 0.0) < self.cooldown_seconds:
            return False

        self._last_logged[key] = now
        dt = datetime.now()
        iso_ts = dt.isoformat(timespec="seconds")
        file_ts = dt.strftime("%Y%m%d_%H%M%S")

        filename = f"{category}_{person_name}_{camera_id}_{file_ts}.jpg"
        snapshot_path = self.snapshot_dir / filename
        cv2.imwrite(str(snapshot_path), frame)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO events (person_name, category, camera_id, confidence, timestamp, snapshot_path)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (person_name, category, camera_id, round(confidence, 4), iso_ts, str(snapshot_path)),
            )

        prefix = "🚨 BLACKLIST ALERT" if category == "blacklist" else "✅ LOGGED"
        print(f"[{iso_ts}] {prefix}: {person_name} on {camera_id} (conf: {confidence:.2f})")
        return True

    def search_events(
        self,
        person_name: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        min_confidence: float = 0.0,
    ) -> list[dict]:
        """Queries logged events by person, ISO-8601 date range, and confidence."""
        query = "SELECT id, person_name, category, camera_id, confidence, timestamp, snapshot_path FROM events WHERE confidence >= ?"
        params: list = [min_confidence]

        if person_name:
            query += " AND person_name = ?"
            params.append(person_name)
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)
        if end_time:
            query += " AND timestamp <= ?"
            params.append(end_time)

        query += " ORDER BY timestamp DESC"

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]