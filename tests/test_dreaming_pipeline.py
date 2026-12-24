from datetime import timedelta

import pytest

from dream_mem.models import now


def markdown(path):
    return {p: p.read_bytes() for p in path.rglob("*.md")}


def test_plan_apply_replay(client, tmp_path):
    client.write("I prefer unittest.", target="user")
    for age in (2, 1, 0):
        client.write("Switched to pytest everywhere.", timestamp=now() - timedelta(days=age))
    client.write("pytest: 1419 passed")
    client.write("My flight is tomorrow.")
    client.write("The service uses Redis for caching.")
    client.write("CI check log: 42 passed", timestamp=now() - timedelta(days=10))
    client.search("pytest")
    before = markdown(tmp_path)
    dry = client.dream(dry_run=True)
    assert markdown(tmp_path) == before and not client.history()
    assert dry.light_stats.counts == {
        "CANDIDATE_PROMOTE": 4,
        "CANDIDATE_PRUNE": 1,
        "KEEP_DAILY": 1,
    }
    assert any(e.recurrence == 1 and e.retrieval_hits for e in dry.light_stats.entries)
    assert len(dry.promoted_items) == 2 and dry.superseded_items[0]["old"] == "I prefer unittest."
    report = client.dream()
    assert report.markdown_diffs == dry.markdown_diffs
    assert report == client.history()[0]
    assert "unittest" not in (tmp_path / "USER.md").read_text()
    assert (tmp_path / "USER.md").read_text().count("pytest") == 1
    assert "Redis" in (tmp_path / "MEMORY.md").read_text()
    assert "1419" in next((tmp_path / "archive").glob("pruned-*.md")).read_text()
    assert not client.search("1419", alpha=0)
    assert client.search("42", alpha=0)
    assert client.dream().markdown_diffs == {}


@pytest.mark.parametrize("old,new", [("npm", "pnpm"), ("UTC", "IST"), ("Flask", "FastAPI")])
def test_topics(client, old, new):
    client.write("I prefer " + old, target="user")
    client.write("I switched to " + new)
    assert client.dream().superseded_items
    assert new in client.boot_context()["files"]["USER.md"]


def test_mixed_note_and_equivalent_word_order(client):
    client.write("CI: 99 passed. The database uses a private connection pool.")
    client.write("A private connection pool the database uses.")
    first = client.dream()
    assert len(first.promoted_items) == 1
    assert not first.pruned_items
    assert "CI:" not in first.promoted_items[0]["content"]


def test_preview_external_edits_leaves_projection_alone(client, tmp_path):
    client.write("Use the original source file.", target="memory")
    path = tmp_path / "MEMORY.md"
    path.write_text("# Memory\n- External change\n")
    snapshot = path.read_bytes()
    store = client.store()
    with client.db.connect() as sql:
        prior = store.guard.hashes(sql)
    client.dream(dry_run=True)
    with client.db.connect() as sql:
        assert prior == store.guard.hashes(sql)
    assert path.read_bytes() == snapshot
