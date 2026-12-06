"""SQLite storage for original documents and their searchable pages."""
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

from .ingest import PageText


class DocumentLibrary:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    name TEXT PRIMARY KEY, original BLOB NOT NULL,
                    pages TEXT NOT NULL, revision INTEGER NOT NULL
                )
            """)

    def save(self, documents: list[tuple[str, bytes, list[PageText]]]) -> None:
        rows = [
            (name, data, json.dumps([asdict(page) for page in pages]))
            for name, data, pages in documents
        ]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            revision = db.execute("SELECT COALESCE(MAX(revision), 0) + 1 FROM documents").fetchone()[0]
            db.executemany("""
                INSERT INTO documents (name, original, pages, revision) VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET original = excluded.original,
                    pages = excluded.pages, revision = excluded.revision
            """, [(*row, revision) for row in rows])

    def read_if_changed(self, previous_revision: int):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN")
            revision = db.execute("SELECT COALESCE(MAX(revision), 0) FROM documents").fetchone()[0]
            if revision == previous_revision:
                return None
            rows = db.execute("SELECT name, pages FROM documents ORDER BY rowid").fetchall()
        return revision, {
            name: [PageText(**page) for page in json.loads(pages)]
            for name, pages in rows
        }
