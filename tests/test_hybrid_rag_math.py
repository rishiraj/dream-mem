from datetime import timedelta

import pytest

from dream_mem.models import now


def test_fusion_decay(client):
    today = now().replace(microsecond=0)
    for age in (30, 0):
        client.write("Vector atlas", timestamp=today - timedelta(days=age))
    client.write("Vector atlas", target="memory")
    hits = client.search("vector atlas", at=today)
    assert len(hits) >= 3
    for h in hits:
        assert h.hybrid_score == pytest.approx(0.7 * h.vec_score + 0.3 * h.bm25_score)
        assert h.decayed_score == pytest.approx(h.hybrid_score * h.decay_factor)
        assert h.mmr_score == pytest.approx(0.7 * h.decayed_score - h.mmr_penalty)
    daily = sorted(
        [h for h in hits if h.source_file.startswith("memory/")], key=lambda h: h.age_days
    )
    assert [h.decay_factor for h in daily] == pytest.approx([1, 0.5], abs=1e-3)
    pinned = next(
        h
        for h in client.search("atlas", at=today + timedelta(days=90))
        if h.source_file == "MEMORY.md"
    )
    assert pinned.age_days > 89 and pinned.decay_factor == 1


def test_mmr(client):
    for text in ("vector atlas", "vector atlas", "atlas observation catalog"):
        client.write(text)
    pure = client.search("vector atlas", top_k=2, mmr_lambda=1)
    assert pure[0].content == pure[1].content
    diverse = client.search("vector atlas", top_k=5, mmr_lambda=0.35)
    assert diverse[0].content != diverse[1].content
    duplicate = [h for h in diverse if h.content == "vector atlas"][1]
    assert duplicate.mmr_penalty == pytest.approx(0.65, abs=1e-5)


def test_safe_lexical_and_aliases(client):
    client.write("My flight departs Friday")
    assert client.search("plane", alpha=1)[0].vec_score > 0
    assert client.search('flight " OR NEAR*', alpha=0)[0].bm25_score > 0
    assert client.search("  ") == []
    with pytest.raises(ValueError):
        client.search("bad", alpha=1.2)
