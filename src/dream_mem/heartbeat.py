"""Deterministic checklist decisions and a file-inbox polling daemon."""

import json
import re
import time
from pathlib import Path

from .models import HeartbeatEvent, now
from .providers.local import clean


def terms(text):
    return {
        x.removesuffix("s")
        for x in re.findall(r"\w+", text.lower())
        if x
        not in {
            "and",
            "or",
            "the",
            "me",
            "for",
            "of",
            "on",
            "if",
            "about",
            "to",
            "when",
            "please",
            "a",
        }
    }


def rules(store, threshold):
    if not store.guard.main:
        raise PermissionError("Personal heartbeat rules are unavailable to groups")
    body = store.read("HEARTBEAT.md") + "\n" + store.read("USER.md")
    parsed = []
    for line in body.splitlines():
        label = re.sub(r"^\[[ xX]\]\s*", "", clean(line))
        limit = re.fullmatch(
            r"(?i)(?:notify |alert )?threshold\s*[:=]\s*(0(?:\.\d+)?|1(?:\.0+)?)", label
        )
        if limit:
            threshold = float(limit[1])
        match = re.match(
            r"(?i)(?:i prefer to )?(flag|notify|alert|skip|ignore|mute|do not notify)\b[: ]*(.*)",
            label,
        )
        if not match:
            continue
        quiet = match[1].lower() in ("skip", "ignore", "mute", "do not notify")
        for clause in re.split(r"\s*(?:/|,|\band\b|\bor\b)\s*", match[2]):
            if terms(clause):
                parsed.append((quiet, terms(clause), label))
    return threshold, parsed


def evaluate(store, events, threshold, *, at=None):
    threshold, checklist = rules(store, threshold)
    stamp = (at or now()).isoformat()
    best = {
        "decision": "NO_REPLY",
        "urgency": 0.0,
        "matched_rule": None,
        "summary": "",
        "timestamp": stamp,
        "threshold": threshold,
    }
    if not isinstance(events, (list, tuple)):
        raise TypeError("Events must be a JSON array")
    for raw in events:
        event = raw if isinstance(raw, HeartbeatEvent) else HeartbeatEvent.model_validate(raw)
        words = terms(event.title + " " + event.body)
        matches = [
            (q, len(keys & words) / len(keys), label)
            for q, keys, label in checklist
            if len(keys & words) >= max(1, len(keys) * (0.75 if q else 0.5))
        ]
        quiet = next((label for q, _, label in reversed(matches) if q), None)
        strength, label = max(((s, l) for q, s, l in matches if not q), default=(0, None))
        urgent = bool(words & {"urgent", "outage", "critical", "sev1", "p0", "failing", "down"})
        score = (
            event.urgency
            if event.urgency is not None
            else (
                min(1, 0.48 + 0.35 * strength + 0.17 * urgent)
                if label
                else 0.35
                if urgent
                else 0.12
            )
        )
        if quiet:
            score = min(score, 0.1)
        notify = not quiet and score >= threshold and bool(label or event.urgency is not None)
        if (notify, score) > (best["decision"] == "ALERT", best["urgency"]):
            best.update(
                decision="ALERT" if notify else "NO_REPLY",
                urgency=round(score, 4),
                matched_rule=quiet or label or ("Explicit urgency threshold" if notify else None),
                summary=("Review " + clean(event.title)[:180]) if notify else "",
            )
    store.guard.heartbeat(best)
    return best


def poll_inbox(client, inbox, interval=30):
    directory = Path(inbox)
    directory.mkdir(parents=True, exist_ok=True)
    if interval <= 0:
        raise ValueError("Expected a positive interval")
    while True:
        for path in sorted(directory.glob("*.json")):
            if path.is_symlink():
                continue
            try:
                result = client.heartbeat_check(json.loads(path.read_text("utf-8")))
            except (ValueError, TypeError):
                path.rename(path.with_suffix(".invalid"))
                continue
            if result["decision"] == "ALERT":
                print(json.dumps(result), flush=True)
            path.rename(path.with_suffix(".done"))
        time.sleep(interval)
