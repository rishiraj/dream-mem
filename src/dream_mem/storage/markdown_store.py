"""Atomic file replacement, crash recovery, and incremental Markdown projection."""

import difflib
import logging
import os
import re
import tempfile
from collections import Counter
from datetime import UTC, datetime

from ..models import DreamRunRecord, MemoryChunk, now, uid
from ..providers.local import LocalDeterministicProvider, clean
from ..providers.openai_compat import ProviderUnavailable
from .scope_guard import digest

DEFAULTS = {
    "AGENTS.md": "# Project instructions\n\n- Keep changes focused and document the verification steps.\n",
    "MEMORY.md": "# Memory\n",
    "USER.md": "# User\n",
    "HEARTBEAT.md": "# Heartbeat\n\n- Flag failing prod alerts / urgent emails\n- Skip routine newsletters and CI passes\n",
}


def atomic_write(path, content):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if hasattr(os, "O_DIRECTORY"):
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read(path):
    return path.read_bytes().decode("utf-8") if path.exists() else ""


def diff(name, before, after):
    lines = difflib.unified_diff(
        before.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name
    )
    return "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for line in lines
    )


PROVENANCE = re.compile(
    r"^\[(\d\d:\d\d(?::\d\d)?)\] \(id:([-\w]+),\s*salience:([01](?:\.\d+)?)(?:,\s*tags:[^)]*)?\)\s*"
)


def parse(scope, name, body, modified):
    daily = name.startswith("memory/")
    kind = "daily" if daily else name[:-3].lower()
    seen = Counter()
    for number, raw in enumerate(body.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith(("#", "<!--", "\x60\x60\x60")) or line == "---":
            continue
        text = re.sub(r"^[-*+]\s+", "", line)
        stamp = modified
        salience = 0.5
        tag = ""
        if daily:
            meta = PROVENANCE.match(text)
            clock = "00:00"
            if meta:
                clock, tag, score = meta.groups()
                salience = min(1, float(score))
                text = text[meta.end() :].strip()
            try:
                stamp = datetime.fromisoformat(name[7:-3] + "T" + clock).replace(tzinfo=UTC)
            except ValueError:
                stamp = datetime.fromisoformat(name[7:-3]).replace(tzinfo=UTC)
        if not text:
            continue
        h = digest(text)
        key = f"{scope}/{name}/{tag}/{h}"
        seen[key] += 1
        yield MemoryChunk(
            id=digest(f"{key}/{seen[key]}"),
            scope=scope,
            source_file=name,
            source_type=kind,
            line_start=number,
            line_end=number,
            content=text,
            content_hash=h,
            created_at=stamp,
            updated_at=modified,
            salience=salience,
        )


class MarkdownStore:
    def __init__(self, guard, provider):
        self.guard = guard
        self.provider = provider
        self.db = guard.db
        self.lock = self.db.lock
        with self.lock:
            self.recover()

    def scaffold(self):
        with self.lock:
            for name, value in DEFAULTS.items():
                if not self.guard.main and name != "MEMORY.md":
                    continue
                path = self.guard.path(name, write=True, human=True)
                if not path.exists():
                    atomic_write(path, value)
            for name in ["memory", "sessions", "archive"] + (
                ["skills"] if self.guard.main else []
            ):
                self.guard.path(name, internal=True).mkdir(
                    exist_ok=True, parents=True, mode=0o700
                )

    def read(self, name):
        return read(self.guard.path(name))

    def sync_workspace(self):
        with self.lock:
            self.recover()
            with self.db.connect() as sql:
                return self.sync(sql)

    def sync(self, sql):
        previous = self.guard.hashes(sql)
        files = {}
        for name in self.guard.files():
            if name == "HEARTBEAT.md":
                continue
            path = self.guard.path(name)
            body = read(path)
            files[name] = (
                digest(body),
                body,
                datetime.fromtimestamp(path.stat().st_mtime, UTC),
            )

        def project(provider, *, rebuild=False):
            reset = rebuild or self.guard.space(sql) != provider.signature
            changed = {
                name: list(parse(self.guard.scope, name, text, mtime))
                for name, (sha, text, mtime) in files.items()
                if reset or previous.get(name) != sha
            }
            # Reuse unchanged chunks even when an editor moved their line numbers.
            cached = {}
            if not reset:
                for name in changed:
                    cached.update(self.guard.vectors_for_file(sql, name))
            rows = [c for page in changed.values() for c in page if c.content_hash not in cached]
            if rows:
                vectors = provider.embed([c.content for c in rows])
                if not reset and self.guard.vector_size(sql) not in (None, vectors.shape[1] * 4):
                    # A local server can replace its model under the same name.
                    return project(provider, rebuild=True)
                for c, v in zip(rows, vectors, strict=True):
                    cached[c.content_hash] = v.astype("<f4").tobytes()
            for page in changed.values():
                for c in page:
                    c.embedding = cached[c.content_hash]
            for name in previous.keys() - files.keys():
                self.guard.replace(sql, name, None, [])
            for name, page in changed.items():
                self.guard.replace(sql, name, files[name][0], page)
            if reset:
                self.guard.space(sql, provider.signature)
            return list(changed) + sorted(previous.keys() - files.keys())

        try:
            return project(self.provider)
        except ProviderUnavailable:
            logging.getLogger(__name__).warning(
                "Embedding provider unavailable. Rebuilding this scope locally."
            )
            return project(LocalDeterministicProvider())

    def recover(self):
        with self.db.connect() as sql:
            batch = self.guard.pending(sql)
            if not batch:
                return
            for name, value in batch["files"].items():
                path = self.guard.path(name, internal=True, write=True, human=batch["human"])
                current = read(path)
                if current != value:
                    if digest(current) != batch["before"][name]:
                        raise RuntimeError(
                            f"Concurrent edit to {name}. Reconcile the pending write before retrying."
                        )
                    atomic_write(path, value)
            self.sync(sql)
            run = DreamRunRecord.model_validate(batch["run"]) if batch["run"] else None
            self.guard.finish(sql, run, batch["ids"], batch.get("receipts", []))

    def commit(self, changes, run=None, ids=(), *, human=False, expected=None, receipts=()):
        """Persist redo intent before replacing files. Index and audit commit together."""
        with self.lock:
            self.recover()
            before = {
                n: digest(read(self.guard.path(n, internal=True, write=True, human=human)))
                for n in changes
            }
            if expected and any(before.get(n) != h for n, h in expected.items()):
                raise RuntimeError("File changed since it was opened. Reload it first.")
            with self.db.connect() as sql:
                self.guard.stage(
                    sql,
                    {
                        "files": changes,
                        "before": before,
                        "human": human,
                        "run": run.model_dump(mode="json") if run else None,
                        "ids": list(ids),
                        "receipts": list(receipts),
                    },
                )
            self.recover()

    def write(self, content, target="daily", tags=(), timestamp=None, salience=0.75):
        return self.append_many([content], target, tags, timestamp, salience)[0]

    def append_many(
        self, contents, target="daily", tags=(), timestamp=None, salience=0.75, *, receipts=()
    ):
        if target not in ("user", "memory", "daily"):
            raise ValueError("Unknown target")
        if target == "user" and not self.guard.main:
            raise PermissionError("USER.md is personal")
        if not 0 <= salience <= 1 or any(not re.fullmatch(r"[\w.-]{1,48}", tag) for tag in tags):
            raise ValueError("Invalid salience or tags")
        stamp = (timestamp or now()).astimezone(UTC)
        name = f"memory/{stamp.date()}.md" if target == "daily" else target.upper() + ".md"
        with self.lock:
            self.recover()
            old = self.read(name)
            body = old or f"# {stamp.date() if target == 'daily' else target.title()}\n"
            if not body.endswith("\n"):
                body += "\n"
            records = []
            for content in contents:
                text = clean(content)
                if not text:
                    raise ValueError("A memory cannot be blank")
                key = uid()
                prefix = (
                    f"[{stamp:%H:%M:%S}] (id:{key}, salience:{salience:.2f}, tags:{','.join(tags)}) "
                    if target == "daily"
                    else ""
                )
                body += f"- {prefix}{text}\n"
                records.append(
                    {
                        "scope": self.guard.scope,
                        "source_file": name,
                        "content": text,
                        "line": len(body.splitlines()),
                        "provenance_id": key if prefix else None,
                    }
                )
            if records:
                self.commit({name: body}, expected={name: digest(old)}, receipts=receipts)
            return records
