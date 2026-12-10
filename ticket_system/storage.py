"""Lưu ticket vào SQLite để không mất khi tải lại trang."""
import sqlite3
from contextlib import closing

from . import config

COLUMNS = ["content", "customer_id", "customer_tier", "created_at", "status",
           "problem_type", "problem_confidence", "problem_source",
           "urgency", "urgency_confidence", "urgency_source",
           "priority", "team", "deadline", "needs_review", "latency_ms", "duplicate_count",
           "correct_problem_type", "correct_urgency"]
OPEN_STATUS = "open"


class TicketStore:
    def __init__(self, path=config.DATABASE_PATH):
        self.path = str(path)
        columns = ", ".join(COLUMNS)
        self._run(f"CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY, {columns})")

    def _run(self, sql, params=()):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            cursor = connection.execute(sql, params)
            return [dict(row) for row in cursor.fetchall()], cursor.lastrowid

    def add(self, record):
        names = [name for name in COLUMNS if name in record]
        sql = (f"INSERT INTO tickets ({', '.join(names)}) "
               f"VALUES ({', '.join('?' * len(names))})")
        return self._run(sql, [record[name] for name in names])[1]

    def list_all(self):
        return self._run("SELECT * FROM tickets ORDER BY id")[0]

    def list_open(self):
        return self._run("SELECT * FROM tickets WHERE status = ?", (OPEN_STATUS,))[0]

    def add_duplicate(self, ticket_id):
        self._run("UPDATE tickets SET duplicate_count = duplicate_count + 1 WHERE id = ?",
                  (ticket_id,))

    def close(self, ticket_id):
        self._run("UPDATE tickets SET status = 'closed' WHERE id = ?", (ticket_id,))

    def save_feedback(self, ticket_id, problem_type, urgency):
        """Nhãn đúng do nhân viên xác nhận, dùng để train lại."""
        self._run("UPDATE tickets SET correct_problem_type = ?, correct_urgency = ?, "
                  "needs_review = 0 WHERE id = ?", (problem_type, urgency, ticket_id))
