from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from dream_mem.storage import markdown_store


def test_incremental_projection(store, tmp_path):
    store.write("I use pytest", tags=["test"])
    assert store.sync_workspace() == []
    path = tmp_path / "MEMORY.md"
    with path.open("a") as f:
        f.write("- Silverfish telemetry\n")
    assert store.sync_workspace() == ["MEMORY.md"]
    with store.db.connect() as sql:
        assert sql.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert sql.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        result = store.guard.lexical(sql, "silverfish")
        row = next(c for c in store.guard.chunks(sql) if c.id in result)
        assert row.line_start == 2 and row.content == "Silverfish telemetry"
        assert np.linalg.norm(np.frombuffer(row.embedding, "<f4")) == pytest.approx(1)
        assert len(row.embedding) == 384 * 4
    path.unlink()
    store.sync_workspace()
    with store.db.connect() as sql:
        assert not store.guard.lexical(sql, "silverfish")


def test_interrupted_commit(store, monkeypatch):
    with monkeypatch.context() as patch:

        def fail(*args):
            raise OSError("simulated power loss")

        patch.setattr(markdown_store, "atomic_write", fail)
        with pytest.raises(OSError):
            store.write("Recover this", target="memory")
    store.sync_workspace()
    assert store.read("MEMORY.md").count("Recover this") == 1
    with store.db.connect() as sql:
        assert store.guard.lexical(sql, "recover")


def test_serialized_appends(store):
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda i: store.write(f"entry {i}", target="memory"), range(10)))
    assert store.read("MEMORY.md").count("entry ") == 10


def test_search_notices_external_edit(client, tmp_path):
    path = tmp_path / "MEMORY.md"
    with path.open("a") as f:
        f.write("- QuasarBeacon uses a custom index.\n")
    assert client.memory_search("QuasarBeacon")[0].content.startswith("QuasarBeacon")
    path.write_text("# Memory\n- Quartz observations\n")
    assert all("QuasarBeacon" not in h.content for h in client.search("QuasarBeacon"))
