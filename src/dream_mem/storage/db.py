"""Single-writer WAL database. All domain reads go through ScopeGuard."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock

FTS = " USING fts5(content,chunk_id UNINDEXED,scope UNINDEXED,tokenize='porter unicode61')"
SCHEMA = (
    """
CREATE TABLE IF NOT EXISTS chunks (
 id TEXT PRIMARY KEY, scope TEXT NOT NULL, source_file TEXT NOT NULL,
 source_type TEXT NOT NULL CHECK(source_type in ('daily','memory','user','agents','skill')),
 line_start INTEGER NOT NULL,line_end INTEGER NOT NULL,content TEXT NOT NULL,
 content_hash TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,
 salience REAL DEFAULT 0.5,retrieval_count INTEGER DEFAULT 0,archived INTEGER DEFAULT 0,
 embedding BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS active ON chunks(scope,archived,source_type);
CREATE INDEX IF NOT EXISTS by_file ON chunks(scope,source_file);
CREATE TABLE IF NOT EXISTS file_hashes(
 scope TEXT NOT NULL,file_path TEXT NOT NULL,sha256 TEXT NOT NULL,last_synced_at TEXT NOT NULL,
 PRIMARY KEY(scope,file_path));
CREATE TABLE IF NOT EXISTS dream_runs(
 scope TEXT NOT NULL,run_id TEXT NOT NULL,started_at TEXT NOT NULL,record TEXT NOT NULL,
 PRIMARY KEY(scope,run_id));
CREATE INDEX IF NOT EXISTS run_history ON dream_runs(scope, started_at);
CREATE TABLE IF NOT EXISTS heartbeat_logs(
 scope TEXT NOT NULL, timestamp TEXT NOT NULL,decision TEXT NOT NULL,urgency REAL NOT NULL,
 payload TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS timeline ON heartbeat_logs(scope,timestamp);
CREATE TABLE IF NOT EXISTS consolidated(
 scope TEXT NOT NULL,chunk_id TEXT NOT NULL,run_id TEXT NOT NULL,PRIMARY KEY(scope,chunk_id),
 FOREIGN KEY(scope,run_id) REFERENCES dream_runs(scope,run_id));
CREATE TABLE IF NOT EXISTS sessions(
 scope TEXT NOT NULL,session_id TEXT NOT NULL,head TEXT,PRIMARY KEY(scope,session_id));
CREATE TABLE IF NOT EXISTS vector_spaces(scope TEXT PRIMARY KEY,signature TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pending(scope TEXT PRIMARY KEY, batch TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts"""
    + FTS
    + ";"
)


def safe_path(root: Path, relative: str):
    path = root
    for part in relative.split("/"):
        if part in ("", ".", "..") or "\\" in part or ":" in part:
            raise ValueError("Invalid path component")
        path = path / part
        if path.is_symlink() or (
            path.exists()
            and not path.is_dir()
            and (not path.is_file() or path.stat().st_nlink != 1)
        ):
            raise ValueError("Links and special files are not allowed in a workspace")
    return path


class Database:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = FileLock(str(safe_path(self.root, ".writer.lock")), timeout=60)
        with self.lock, self.connect() as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > 2:
                raise RuntimeError("This workspace requires a newer dream-mem")
            if version < 1:
                conn.executescript("BEGIN IMMEDIATE;" + SCHEMA + "PRAGMA user_version=1;COMMIT;")

            if version < 2:
                conn.executescript("""BEGIN IMMEDIATE;
                  CREATE TABLE IF NOT EXISTS capture_receipts(
                    scope TEXT NOT NULL, session TEXT NOT NULL, receipt TEXT NOT NULL,
                    PRIMARY KEY(scope,session,receipt));
                  PRAGMA user_version=2;COMMIT;""")

    @contextmanager
    def connect(self):
        for suffix in ("-wal", "-shm", "-journal"):
            safe_path(self.root, "dream_mem.db" + suffix)
        db = sqlite3.connect(safe_path(self.root, "dream_mem.db"), timeout=30)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()
