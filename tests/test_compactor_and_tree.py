import json

from dream_mem import DreamMem


def test_fork_rewind(client, tmp_path):
    tree = client.session("work")
    a = tree.append("user", "first")
    b = tree.append("assistant", "second")
    c = tree.append("user", "left")
    d = tree.append("user", "right", parent_id=b.id)
    assert tree.lineage() == [a, b, d]
    assert tree.rewind(c.id) == [a, b, c]
    assert DreamMem(tmp_path).session("work").lineage() == [a, b, c]
    rows = [json.loads(s) for s in (tmp_path / "sessions/work.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and rows[2]["parent_id"] == rows[3]["parent_id"]


def test_preflush_and_tail(client, monkeypatch):
    tree = client.session("launch")
    tree.append("user", "I prefer pytest. The launch meeting is tomorrow.", token_count=130)
    tree.append("assistant", "The service uses a queue.", token_count=115)
    assert not client.compact("launch")["compacted"]
    tail = tree.append(
        "assistant", "  literal \n code ✅", token_count=80, tool_calls=[{"name": "inspect"}]
    )
    summarize = client.provider.summarize

    def check(texts, budget):
        assert any(
            "I prefer pytest" in p.read_text() for p in (client.workspace / "memory").glob("*.md")
        )
        return summarize(texts, budget)

    monkeypatch.setattr(client.provider, "summarize", check)
    result = client.compact("launch")
    assert result["messages"][-1] == tail.model_dump(mode="json")
    assert result["tokens_before"] == 325 and result["tokens_after"] < 320
    assert result["tokens_freed"] == 325 - result["tokens_after"]
    assert len(result["flushed_items"]) == 3
    assert [n.role for n in tree.lineage()] == ["summary", "assistant"]
    assert len(tree.lineage(raw=True)) == 3
    tree.append("user", "more work", token_count=270)
    assert client.compact("launch")["compacted"]
    assert len(tree.lineage(raw=True)) == 4


def test_oversized_tail_and_unicode_line_separator(client):
    import pytest

    tree = client.session("huge")
    tree.append("user", "older decision", token_count=34)
    tree.append("user", "Unicode\u2028separator", token_count=500)
    with pytest.raises(ValueError, match="Verbatim tail"):
        client.compact("huge")
    assert tree.lineage()[-1].content == "Unicode\u2028separator"
