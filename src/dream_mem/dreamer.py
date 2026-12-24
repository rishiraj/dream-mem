"""Light scores evidence. Deep prepares edits. REM applies a recoverable plan."""

import re
from collections import Counter, defaultdict
from datetime import timedelta

import numpy as np

from .facts import UNCERTAIN, UPDATE, conflict, setting
from .models import DreamRunRecord, LightItem, LightSleepReport, now
from .providers.local import PERSON, LocalDeterministicProvider, clean
from .storage.markdown_store import diff, read
from .storage.scope_guard import digest


def light(chunks, provider, cfg, stamp):
    entries = []
    if chunks:
        matrix = np.stack([np.frombuffer(c.embedding, "<f4") for c in chunks])
    for i, c in enumerate(chunks):
        similar = int(np.sum(matrix @ matrix[i] >= cfg.similarity)) - 1
        recurrence = min(1.0, max(0, similar) / 2)
        age = max(0.0, (stamp - c.created_at).total_seconds() / 86400)
        recency = 2 ** (-age / 7)
        durable = provider.durability(c.content)
        score = (
            0.5 * durable
            + 0.15 * recency
            + 0.18 * recurrence
            + 0.12 * (1 - 2 ** (-c.retrieval_count / 3))
            + 0.05 * c.salience
        )
        if durable == 0:
            score *= 0.3
        decision = "KEEP_DAILY"
        if score <= cfg.prune_threshold and durable < 0.15:
            decision = "CANDIDATE_PRUNE"
        elif score >= cfg.promote_threshold and durable > 0.3:
            decision = "CANDIDATE_PROMOTE"
        entries.append(
            LightItem(
                id=c.id,
                content=c.content,
                source_file=c.source_file,
                line=c.line_start,
                recurrence=recurrence,
                recency=recency,
                durability=durable,
                retrieval_hits=c.retrieval_count,
                score=score,
                decision=decision,
            )
        )
    return LightSleepReport(entries=entries, counts=dict(Counter(e.decision for e in entries)))


def normalize(s):
    return re.sub(r"\W+", " ", clean(s).casefold()).strip()


def section_for(text, target):
    if target == "USER.md":
        return "Workflow & Preferences"
    if re.search(r"(?i)architect|service|queue|cache|database|store|layer|lesson|worker", text):
        return "Architecture & Lessons"
    return "Environment & Tooling"


def insert(body, heading, text):
    lines = body.splitlines(True)
    title = "## " + heading
    start = next((i for i, s in enumerate(lines) if s.strip() == title), None)
    if start is None:
        return body.rstrip() + "\n\n" + title + "\n\n- " + text + "\n"
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("#")), len(lines))
    return (
        "".join(lines[:end]).rstrip()
        + "\n- "
        + text
        + "\n"
        + ("\n" if end < len(lines) else "")
        + "".join(lines[end:])
    )


def cluster_facts(facts, threshold):
    """Conservatively combine near-identical paraphrases within each destination."""
    if len(facts) < 2:
        return facts
    matrix = LocalDeterministicProvider().embed([f["content"] for f in facts])
    kept = []
    # Keep qualifiers and numbers intact even for very similar descriptions.
    protected = [
        set(re.findall(r"(?i)\b(?:not|never|no|without|except|\d+)\b", f["content"]))
        for f in facts
    ]
    for i in reversed(range(len(facts))):
        fact = facts[i]
        if any(
            facts[j]["target"] == fact["target"]
            and protected[i] == protected[j]
            and setting(fact["content"]) == setting(facts[j]["content"])
            and LocalDeterministicProvider.topic(fact["content"])
            == LocalDeterministicProvider.topic(facts[j]["content"])
            and float(matrix[i] @ matrix[j]) >= max(0.93, threshold)
            for j in kept
        ):
            continue
        kept.append(i)
    return [facts[i] for i in reversed(kept)]


def deep(store, report, original, stamp, cfg):
    to_prune = defaultdict(set)
    pruned = []
    facts = {}
    resolved = []
    review = []
    ids = []
    provider = store.provider
    personal = store.guard.main
    for e in report.entries:
        if e.decision == "CANDIDATE_PRUNE":
            to_prune[e.source_file].add(e.line)
            pruned.append(e.model_dump())
            ids.append(e.id)
        if e.decision != "CANDIDATE_PROMOTE":
            continue
        items = provider.extract(e.content)
        if not items and e.recurrence > 0 and not e.content.endswith("?"):
            items = [e.content]
        for fact in items:
            if provider.durability(fact) < 0.3:
                continue
            if UNCERTAIN.search(fact):
                review.append({"reason": "qualified or uncertain statement", "new": fact})
                continue
            slot = setting(fact)
            target = "MEMORY.md"
            if personal and (PERSON.search(fact) or (slot and slot.topic == "timezone")):
                target = "USER.md"
            # An implicit "Switched to ..." may update a single matching setting.
            if (
                slot
                and personal
                and not slot.entity
                and UPDATE.search(fact)
                and not re.match(r"(?i)^i\b", fact)
            ):
                matches = {
                    name
                    for name in ("USER.md", "MEMORY.md")
                    for line in original[name].splitlines()
                    if line.startswith(("- ", "* "))
                    and (old := setting(line))
                    and old.key == slot.key
                }
                if len(matches) == 1:
                    target = matches.pop()
                elif matches:
                    review.append({"reason": "ambiguous destination", "new": fact})
                    continue
            key = (target, slot.key if slot else normalize(fact))
            prior = [
                clean(line)
                for line in original[target].splitlines()
                if line.startswith(("- ", "* "))
                and slot
                and (old := setting(line))
                and old.key == slot.key
                and old.value != slot.value
            ]
            if key in facts and slot and setting(facts[key]["content"]).value != slot.value:
                prior.append(facts[key]["content"])
            if prior and not all(conflict(old, fact) for old in prior):
                review.append(
                    {"reason": "no explicit update", "old": prior, "new": fact, "target": target}
                )
                continue
            if key in facts and facts[key]["content"] in prior:
                resolved.append({"old": facts[key]["content"], "new": fact, "target": target})
            facts[key] = {
                "target": target,
                "content": fact,
                "source": e.id,
                "heading": section_for(fact, target),
            }
            ids.append(e.id)
    changes = {}
    if pruned:
        name = f"archive/pruned-{stamp.date()}.md"
        original[name] = read(store.guard.path(name, internal=True))
        archive = original[name] or "# Pruned entries\n"
        for file, remove in to_prune.items():
            lines = original[file].splitlines(True)
            changes[file] = "".join(s for i, s in enumerate(lines, 1) if i not in remove)
            archive += (
                "\n## "
                + file
                + "\n"
                + "".join(lines[i - 1].rstrip("\r\n") + "\n" for i in sorted(remove))
            )
        changes[name] = archive
    return (
        changes,
        pruned,
        cluster_facts(list(facts.values()), cfg.similarity),
        resolved,
        set(ids),
        review,
    )


def rem(store, original, changes, facts, resolved):
    promoted = []
    superseded = list(resolved)
    for fact in facts:
        name = fact["target"]
        text = fact["content"]
        body = changes.get(name, original[name]) or "# " + name[:-3].title() + "\n"
        kept = []
        exists = False
        for line in body.splitlines(True):
            if line.lstrip().startswith(("- ", "* ")):
                old = clean(line)
                if normalize(text) == normalize(old):
                    exists = True
                elif conflict(old, text):
                    superseded.append({"old": old, "new": text, "target": name})
                    continue
            kept.append(line)
        body = "".join(kept)
        if not exists:
            body = insert(body, fact["heading"], text)
            promoted.append(fact)
        if body != original[name]:
            changes[name] = body
    return promoted, superseded


def dream(store, cfg, dry_run=False, emit=None):
    send = emit or (lambda stage, payload: None)
    guard = store.guard
    stamp = now()
    with store.lock:
        with store.db.connect() as sql:
            sql.execute("BEGIN")
            store.sync(sql)
            chunks = [
                c
                for c in guard.chunks(sql, unseen=True)
                if stamp.date() - timedelta(days=cfg.lookback_days - 1)
                <= c.created_at.date()
                <= stamp.date()
            ]
            hashes = guard.hashes(sql)
            if dry_run:
                sql.rollback()
        chunks.sort(key=lambda c: (c.created_at, c.line_start))
        original = {n: store.read(n) for n in hashes}
        if any(digest(original[n]) != h for n, h in hashes.items()):
            raise RuntimeError("Markdown changed during planning. Retry the dream.")
        original.setdefault("MEMORY.md", "")
        if guard.main:
            original.setdefault("USER.md", "")
        report = light(chunks, store.provider, cfg, stamp)
        send("light", report.model_dump())
        changes, pruned, facts, conflicts, ids, review = deep(store, report, original, stamp, cfg)
        promoted, superseded = rem(store, original, changes, facts, conflicts)
        deep_stats = {
            "needs_review": review,
            "extracted": facts,
            "pruned": len(pruned),
            "clusters": len(facts),
            "contradictions": superseded,
        }
        send("deep", dict(**deep_stats, pruned_items=pruned))
        diffs = {n: diff(n, original[n], v) for n, v in changes.items() if v != original[n]}
        run = DreamRunRecord(
            scope=guard.scope,
            started_at=stamp,
            dry_run=dry_run,
            light_stats=report,
            deep_stats=deep_stats,
            rem_stats={
                "promoted": len(promoted),
                "superseded": len(superseded),
                "files": len(diffs),
            },
            pruned_items=pruned,
            promoted_items=promoted,
            superseded_items=superseded,
            markdown_diffs=diffs,
        )
        if not dry_run:
            store.commit(
                changes,
                run,
                ids,
                expected={n: digest(original[n]) for n in changes},
            )
        send("rem", run.model_dump(mode="json"))
        return run
