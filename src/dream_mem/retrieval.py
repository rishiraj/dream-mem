"""Exact cosine and scoped FTS5 ranking, followed by greedy MMR."""

import re

import numpy as np

from .facts import setting
from .models import SearchHit, now
from .providers.local import STOP, LocalDeterministicProvider
from .providers.openai_compat import ProviderUnavailable


def search(store, query, cfg, *, at=None, record=True):
    terms = list(dict.fromkeys(w for w in re.findall(r"\w+", query.casefold()) if w not in STOP))
    if not terms:
        return []
    match = " OR ".join(f'"{word}"' for word in terms[:64])
    guard = store.guard
    with store.lock, store.db.connect() as sql:
        store.recover()
        store.sync(sql)
        chunks = guard.chunks(sql)
        if not chunks:
            return []
        # Archive remains inspectable on disk, but processed and superseded daily settings
        # no longer outrank their replacements in SDK, MCP, CLI or dashboard searches.
        processed = guard.processed(sql)
        if processed:
            active = {}
            for c in chunks:
                if c.source_type in ("user", "memory") and (slot := setting(c.content)):
                    active.setdefault(slot.key, set()).add(slot.value)
            chunks = [
                c
                for c in chunks
                if c.source_type != "daily"
                or c.id not in processed
                or not (slot := setting(c.content))
                or slot.key not in active
                or slot.value in active[slot.key]
            ]
        if not chunks:
            return []
        lexical = guard.lexical(sql, match)
        provider = (
            store.provider
            if guard.space(sql) == store.provider.signature
            else LocalDeterministicProvider()
        )
        try:
            vector = provider.embed([query])[0]
            docs = np.stack([np.frombuffer(c.embedding, "<f4") for c in chunks])
            if docs.shape[1] != len(vector):
                raise ProviderUnavailable("Embedding dimension changed")
        except (ProviderUnavailable, ValueError):
            batch = LocalDeterministicProvider().embed([query] + [c.content for c in chunks])
            vector, docs = batch[0], batch[1:]
        vec = np.clip(docs @ vector, 0, 1).astype(float)
        raw = np.array([lexical.get(c.id, 0.0) for c in chunks])
        span = np.ptp(raw)
        bm = (raw - raw.min()) / span if span > 0 and len(raw) > 2 else -np.expm1(-raw * 1e6)
        hybrid = cfg.alpha * vec + (1 - cfg.alpha) * bm
        stamp = at or now()
        age = np.array([max(0.0, (stamp - c.created_at).total_seconds() / 86400) for c in chunks])
        decay = np.exp2(-age / cfg.decay_half_life_days)
        if not cfg.apply_decay_to_durable:
            decay[[c.source_type != "daily" for c in chunks]] = 1.0
        scores = decay * hybrid
        selected = []
        available = scores > 0
        similarity = np.zeros(len(chunks))
        while available.any() and len(selected) < cfg.top_k:
            penalty = (1 - cfg.mmr_lambda) * similarity
            mmr = cfg.mmr_lambda * scores - penalty
            i = int(np.argmax(np.where(available, mmr, -np.inf)))
            c = chunks[i]
            available[i] = False
            selected.append(
                SearchHit(
                    id=c.id,
                    content=c.content,
                    scope=c.scope,
                    source_file=c.source_file,
                    line_range=(c.line_start, c.line_end),
                    vec_score=vec[i],
                    bm25_score=bm[i],
                    hybrid_score=hybrid[i],
                    age_days=age[i],
                    decay_factor=decay[i],
                    decayed_score=scores[i],
                    mmr_penalty=penalty[i],
                    mmr_score=mmr[i],
                    final_rank=len(selected) + 1,
                )
            )
            cos = np.clip(docs @ docs[i], -1, 1)
            similarity = cos if len(selected) == 1 else np.maximum(similarity, cos)
        if record:
            guard.hit(sql, [h.id for h in selected])
        return selected
