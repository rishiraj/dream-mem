"""Closed path vocabulary and parameterized, scope-bound repository operations."""

import hashlib
import json
import re
from datetime import date

from ..models import DreamRunRecord, MemoryChunk, Scope, now
from .db import FTS, Database, safe_path

ID = r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}"
DAY = r"\d{4}-\d\d-\d\d"


def identifier(value):
    if not re.fullmatch(ID, value):
        raise ValueError("Invalid session or skill identifier")
    return value


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class ScopeGuard:
    def __init__(self, db: Database, scope: str):
        self.scope = str(Scope(scope))
        self.db = db
        self.main = self.scope == "main"
        self.prefix = "" if self.main else f"groups/{self.scope[6:]}/"
        # BM25 reads collection statistics. A shared MATCH table leaks information
        # even if matching rows are filtered by scope.
        self.fts = "chunks_fts" if self.main else "chunks_fts_" + digest(self.scope)
        if not self.main:
            with db.lock, db.connect() as sql:
                sql.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {self.fts}" + FTS)

    def path(self, name, *, internal=False, write=False, human=False):
        if name == "AGENTS.md":
            if write and not (human and self.main):
                raise PermissionError("Only the workspace owner may edit shared instructions")
            return safe_path(self.db.root, name)
        allowed = name == "MEMORY.md" or (self.main and name in ("USER.md", "HEARTBEAT.md"))
        if re.fullmatch(rf"memory/{DAY}\.md", name):
            date.fromisoformat(name[7:-3])
            allowed = True
        if internal:
            allowed = (
                allowed
                or name in ("memory", "sessions", "archive")
                or bool(re.fullmatch(rf"sessions/{ID}\.jsonl|archive/pruned-{DAY}\.md", name))
            )
            if self.main:
                allowed = (
                    allowed
                    or name == "skills"
                    or bool(re.fullmatch(rf"skills/{ID}/SKILL.md", name))
                )
        if not allowed:
            raise ValueError("Path outside the scope's allowed files")
        return safe_path(self.db.root, self.prefix + name)

    def files(self):
        names = ["AGENTS.md", "MEMORY.md"]
        if self.main:
            names += ["USER.md", "HEARTBEAT.md"]
        daily = self.path("memory", internal=True)
        names.extend(
            sorted(
                "memory/" + p.name
                for p in daily.glob("*.md")
                if re.fullmatch(DAY + r"\.md", p.name)
            )
        )
        return [n for n in names if self.path(n).is_file()]

    def chunks(self, sql, *, unseen=False):
        suffix = ""
        if unseen:
            suffix = """ AND source_type='daily' AND NOT EXISTS (
                SELECT 1 FROM consolidated c WHERE c.scope=chunks.scope AND c.chunk_id=chunks.id)"""
        rows = sql.execute(
            "SELECT * FROM chunks WHERE scope=? AND archived=0"
            + suffix
            + " ORDER BY source_file,line_start",
            (self.scope,),
        )
        return [MemoryChunk(**dict(r)) for r in rows]

    def processed(self, sql):
        return {
            row[0]
            for row in sql.execute(
                "SELECT chunk_id FROM consolidated WHERE scope=?", (self.scope,)
            )
        }

    def lexical(self, sql, match):
        if not match:
            return {}
        return dict(
            sql.execute(
                f"SELECT chunk_id,-bm25({self.fts}) FROM {self.fts} "
                f"WHERE scope=? AND {self.fts} MATCH ?",
                (self.scope, match),
            )
        )

    def hit(self, sql, ids):
        sql.executemany(
            "UPDATE chunks SET retrieval_count=retrieval_count+1 WHERE scope=? AND id=?",
            [(self.scope, i) for i in ids],
        )

    def vector_size(self, sql):
        row = sql.execute(
            "SELECT length(embedding) FROM chunks WHERE scope=? AND archived=0 LIMIT 1",
            (self.scope,),
        ).fetchone()
        return row[0] if row else None

    def vectors_for_file(self, sql, name):
        return dict(
            sql.execute(
                "SELECT content_hash,embedding FROM chunks WHERE scope=? AND source_file=? AND archived=0",
                (self.scope, name),
            )
        )

    def hashes(self, sql):
        return dict(
            sql.execute("SELECT file_path,sha256 FROM file_hashes WHERE scope=?", (self.scope,))
        )

    def space(self, sql, signature=None):
        if signature:
            sql.execute(
                "INSERT OR REPLACE INTO vector_spaces VALUES(?,?)", (self.scope, signature)
            )
        row = sql.execute(
            "SELECT signature FROM vector_spaces WHERE scope=?", (self.scope,)
        ).fetchone()
        return row[0] if row else None

    def replace(self, sql, name, sha, chunks):
        key = (self.scope, name)
        old = {
            r[0]: r[1:]
            for r in sql.execute(
                "SELECT id,retrieval_count,created_at,updated_at FROM chunks WHERE scope=? AND source_file=?",
                key,
            )
        }
        sql.executemany(
            f"DELETE FROM {self.fts} WHERE scope=? AND chunk_id=?", [(self.scope, i) for i in old]
        )
        sql.execute("DELETE FROM chunks WHERE scope=? AND source_file=?", key)
        sql.execute("DELETE FROM file_hashes WHERE scope=? AND file_path=?", key)
        if sha is None:
            return
        sql.execute("INSERT INTO file_hashes VALUES(?,?,?,?)", (*key, sha, now().isoformat()))
        for c in chunks:
            if c.scope != self.scope or c.source_file != name:
                raise ValueError("Mismatched projection")
            count, start, end = old.get(
                c.id, (0, c.created_at.isoformat(), c.updated_at.isoformat())
            )
            sql.execute(
                """INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0,?)""",
                (
                    c.id,
                    self.scope,
                    name,
                    c.source_type,
                    c.line_start,
                    c.line_end,
                    c.content,
                    c.content_hash,
                    start,
                    end,
                    c.salience,
                    count,
                    c.embedding,
                ),
            )
            sql.execute(
                f"INSERT INTO {self.fts}(content,chunk_id,scope) VALUES(?,?,?)",
                (c.content, c.id, self.scope),
            )

    def pending(self, sql):
        row = sql.execute("SELECT batch FROM pending WHERE scope=?", (self.scope,)).fetchone()
        return json.loads(row[0]) if row else None

    def stage(self, sql, batch):
        sql.execute("INSERT INTO pending VALUES(?,?)", (self.scope, json.dumps(batch)))

    def receipts(self, sql, session):
        return {
            r[0]
            for r in sql.execute(
                "SELECT receipt FROM capture_receipts WHERE scope=? AND session=?",
                (self.scope, session),
            )
        }

    def finish(self, sql, run, ids, receipts=()):
        sql.executemany(
            "INSERT OR IGNORE INTO capture_receipts VALUES(?,?,?)",
            [(self.scope, session, key) for session, key in receipts],
        )
        if run:
            if run.scope != self.scope:
                raise ValueError("Invalid run scope")
            sql.execute(
                "INSERT INTO dream_runs VALUES(?,?,?,?)",
                (self.scope, run.run_id, run.started_at.isoformat(), run.model_dump_json()),
            )
            sql.executemany(
                "INSERT OR REPLACE INTO consolidated VALUES(?,?,?)",
                [(self.scope, i, run.run_id) for i in ids],
            )
        sql.execute("DELETE FROM pending WHERE scope=?", (self.scope,))

    def history(self, limit=20):
        with self.db.connect() as sql:
            return [
                DreamRunRecord.model_validate_json(r[0])
                for r in sql.execute(
                    "SELECT record FROM dream_runs WHERE scope=? ORDER BY started_at DESC LIMIT ?",
                    (self.scope, limit),
                )
            ]

    def head(self, session, update=None):
        with self.db.connect() as sql:
            if update is not None:
                sql.execute(
                    "INSERT OR REPLACE INTO sessions VALUES(?,?,?)", (self.scope, session, update)
                )
            r = sql.execute(
                "SELECT head FROM sessions WHERE scope=? AND session_id=?", (self.scope, session)
            ).fetchone()
            return r[0] if r else None

    def heartbeat(self, event=None):
        with self.db.connect() as sql:
            if event is not None:
                sql.execute(
                    "INSERT INTO heartbeat_logs VALUES(?,?,?,?,?)",
                    (
                        self.scope,
                        event["timestamp"],
                        event["decision"],
                        event["urgency"],
                        json.dumps(event),
                    ),
                )
            rows = sql.execute(
                "SELECT payload FROM heartbeat_logs WHERE scope=? ORDER BY timestamp DESC LIMIT 120",
                (self.scope,),
            )
            return [json.loads(r[0]) for r in rows][::-1]
