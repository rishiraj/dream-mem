"""Read headers on boot. Review completed branches on a bounded worker pool."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .models import SkillMeta, tokens
from .providers.local import fit
from .storage.markdown_store import atomic_write, read
from .storage.scope_guard import digest, identifier

POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="skill-review")


def _header(path: Path):
    with path.open(encoding="utf-8") as stream:
        if stream.readline(128).strip() != "---":
            raise ValueError("Missing skill frontmatter")
        lines = []
        for _ in range(80):
            line = stream.readline(1024)
            if line.strip() == "---":
                return SkillMeta.model_validate(yaml.safe_load("".join(lines)))
            if not line:
                break
            lines.append(line)
    raise ValueError("Invalid skill frontmatter")


def skill_path(store, name):
    if not store.guard.main:
        raise PermissionError("Skills are personal")
    return store.guard.path(f"skills/{identifier(name)}/SKILL.md", internal=True)


def get_skill_index(store):
    if not store.guard.main:
        return []
    items = []
    for directory in sorted(store.guard.path("skills", internal=True).glob("*")):
        if directory.name.startswith("."):
            continue
        path = skill_path(store, directory.name)
        if not path.exists():
            continue
        meta = _header(path)
        if meta.name != directory.name:
            raise ValueError("Skill name must match its directory")
        description = fit(meta.description, 18)
        triggers = [fit(x, 6) for x in meta.triggers[:2]]
        item = {"name": meta.name, "description": description, "triggers": triggers}
        while tokens(yaml.safe_dump(item)) >= 50 and triggers:
            triggers.pop()
        while tokens(yaml.safe_dump(item)) >= 50 and item["description"]:
            item["description"] = item["description"][:-1]
        items.append(item)
    return items


def skill_view(store, name):
    return skill_path(store, name).read_text("utf-8")


def review_trace_for_skill(tree, min_tool_calls=10, head=None):
    store = tree.store
    if not store.guard.main:
        raise PermissionError("Skills are personal")
    nodes = tree.lineage(head, raw=True)
    calls = [c for node in nodes for c in node.tool_calls]
    if min_tool_calls < 1:
        raise ValueError("min_tool_calls must be positive")
    if len(calls) < min_tool_calls:
        return {"created": False, "reason": "short trace", "tool_calls": len(calls)}
    outcomes = {
        n.tool_call_id: n.success
        for n in nodes
        if n.role == "tool" and n.tool_call_id and n.success is not None
    }
    evidence = {"failed": 0, "unknown": 0, "duplicates": 0, "successful": 0}
    steps = []
    tools = []
    seen = set()
    for call in calls:
        fn = call.get("function", call)
        if not isinstance(fn, dict):
            continue
        success = outcomes.get(call.get("id"), call.get("success"))
        if success is None and type(call.get("exit_code")) is int:
            success = call["exit_code"] == 0
        if success is not True:
            evidence["failed" if success is False else "unknown"] += 1
            continue
        evidence["successful"] += 1
        tool = re.sub("[^a-zA-Z0-9_.-]", "", str(fn.get("name", "")))[:48]
        if not tool:
            continue
        args = fn.get("arguments", fn.get("args", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        step = store.provider.steps([{"name": tool, "arguments": args}])[0]
        # Repeated inspection before any change is redundant. Keep validation after mutations.
        mutation = bool(
            re.search(
                r"edit|patch|write|create|delete|update|replace|move|apply", tool, re.IGNORECASE
            )
        )
        if not mutation and step in seen:
            evidence["duplicates"] += 1
            continue
        if mutation:
            seen.clear()
        else:
            seen.add(step)
        steps.append(step)
        if tool not in tools:
            tools.append(tool)
    if len(steps) < 2:
        return {
            "created": False,
            "reason": "insufficient successful steps",
            "tool_calls": len(calls),
            "evidence": evidence,
        }
    slug = re.sub("[^a-z0-9]+", "-", "-".join(tools[:3]).lower()).strip("-")[:38] or "workflow"
    signature = "|".join(tools) + "|" + steps[0]
    slug = "review-" + slug + "-" + digest(signature)[:6]
    meta = SkillMeta(
        name=slug,
        description=fit("Repeat the " + " → ".join(tools[:4]) + " workflow.", 16),
        triggers=[fit(x, 5) for x in tools[:2]],
    )
    marker = "<!-- dream-mem generated procedure -->"
    with store.lock:
        path = skill_path(store, slug)
        previous = read(path)
        if previous and marker not in previous:
            raise ValueError("Cannot overwrite a human-authored skill")
        body = (
            "---\n"
            + yaml.safe_dump(meta.model_dump(), sort_keys=False, allow_unicode=True)
            + "---\n"
        )
        body += f"\n# {slug.replace('-', ' ').title()}\n\n{marker}\n\n"
        body += (
            "Inspect the target repository and review arguments before running these steps.\n\n"
        )
        body += "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1))
        body += "\n\nCheck the resulting diff and record which checks passed.\n"
        body += f"\nEvidence: {evidence['successful']} successful calls. Excluded {evidence['failed']} failures, {evidence['unknown']} unknown outcomes and {evidence['duplicates']} repeated inspections.\n"
        if previous and previous != body and (evidence["failed"] or evidence["unknown"]):
            return {
                "created": False,
                "updated": False,
                "reason": "preserved previous procedure",
                "name": slug,
                "evidence": evidence,
            }
        if previous != body:
            atomic_write(path, body)
        return {
            "created": not previous,
            "updated": bool(previous and previous != body),
            "name": slug,
            "tool_calls": len(calls),
            "steps": len(steps),
            "evidence": evidence,
            "tokens": tokens(body),
        }


def schedule_review(tree, min_tool_calls):
    # Capture the selected branch before the caller can move its head.
    with tree.store.lock:
        head = tree.current(tree.nodes())
        if head is None:
            from concurrent.futures import Future

            result = Future()
            result.set_result({"created": False, "reason": "empty trace", "tool_calls": 0})
            return result
    return POOL.submit(review_trace_for_skill, tree, min_tool_calls, head)
