"""Append-only session trees with separately addressable summary checkpoints."""

import json
import os

from .models import SessionNode, tokens
from .storage.markdown_store import read
from .storage.scope_guard import identifier


class SessionTree:
    def __init__(self, store, session_id):
        self.store = store
        self.name = identifier(session_id)

    @property
    def path(self):
        return self.store.guard.path(f"sessions/{self.name}.jsonl", internal=True)

    def nodes(self):
        return {
            node.id: node
            for node in (
                SessionNode.model_validate_json(line)
                for line in read(self.path).split("\n")
                if line.strip()
            )
        }

    def current(self, nodes):
        head = self.store.guard.head(self.name)
        if head is None and nodes:
            return next(reversed(nodes))
        if head and head not in nodes:
            raise ValueError("Missing session head")
        return head

    def append(
        self,
        role,
        content,
        parent_id=None,
        token_count=None,
        tool_calls=None,
        *,
        tail_ids=(),
        event_key=None,
        tool_call_id=None,
        success=None,
    ):
        with self.store.lock:
            nodes = self.nodes()
            if event_key:
                existing = next((n for n in nodes.values() if n.event_key == event_key), None)
                if existing:
                    return existing
            parent = parent_id if parent_id is not None else self.current(nodes)
            if parent is not None and parent not in nodes:
                raise ValueError("Unknown parent")
            calls = tool_calls or []
            if token_count is None:
                token_count = tokens(content) + (tokens(json.dumps(calls)) if calls else 0)
            node = SessionNode(
                parent_id=parent,
                role=role,
                content=content,
                token_count=token_count,
                tool_calls=calls,
                tail_ids=list(tail_ids),
                event_key=event_key,
                tool_call_id=tool_call_id,
                success=success,
            )
            self.path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(node.model_dump_json() + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.store.guard.head(self.name, node.id)
            return node

    def lineage(self, head=None, *, raw=False):
        with self.store.lock:
            nodes = self.nodes()
            cursor = head if head is not None else self.current(nodes)
            reverse = []
            seen = set()
            while cursor:
                if cursor not in nodes or cursor in seen:
                    raise ValueError("Invalid branch")
                seen.add(cursor)
                node = nodes[cursor]
                if node.role == "summary":
                    if not raw:
                        reverse.extend(nodes[i] for i in reversed(node.tail_ids))
                        reverse.append(node)
                        break
                else:
                    reverse.append(node)
                cursor = node.parent_id
            return list(reversed(reverse))

    def rewind(self, node_id):
        with self.store.lock:
            if node_id not in self.nodes():
                raise ValueError("Unknown node")
            self.store.guard.head(self.name, node_id)
            return self.lineage()


class SilentMemoryFlusher:
    def __init__(self, store):
        self.store = store

    def flush(self, older):
        facts = list(
            dict.fromkeys(
                f
                for n in older
                if n.role in ("user", "assistant")
                for f in self.store.provider.extract(n.content)
            )
        )
        return self.store.append_many(facts, tags=["flush"])


class ContextCompactor:
    def __init__(self, tree, config, boot):
        self.tree = tree
        self.config = config
        self.boot = boot

    def compact(self, force=False):
        cfg = self.config
        with self.tree.store.lock:
            turns = self.tree.lineage()
            system = {
                "role": "system",
                "content": self.boot["context"],
                "token_count": self.boot["token_count"],
            }
            before = sum(t.token_count for t in turns)
            result = {
                "flushed_items": [],
                "tokens_before": before,
                "tokens_after": before,
                "tokens_freed": 0,
                "compacted": False,
                "messages": [system] + [t.model_dump(mode="json") for t in turns],
            }
            if system["token_count"] >= cfg.window_limit:
                raise ValueError("Boot context exceeds the configured window")
            if not turns or (
                not force
                and before < cfg.flush_threshold
                and before + system["token_count"] < cfg.window_limit
            ):
                return result
            cut = len(turns)
            tail_cost = 0
            # Preserve whole turns. Never split a tool call or truncate the last message.
            while cut and tail_cost < cfg.keep_recent_tokens and turns[cut - 1].role != "summary":
                if (
                    tail_cost + turns[cut - 1].token_count + system["token_count"]
                    >= cfg.window_limit
                ):
                    raise ValueError(
                        "Verbatim tail cannot fit. Split oversized turns before appending."
                    )
                cut -= 1
                tail_cost += turns[cut].token_count
            older, tail = turns[:cut], turns[cut:]
            if not older or (len(older) == 1 and older[0].role == "summary"):
                if before + system["token_count"] >= cfg.window_limit:
                    raise ValueError("A single turn exceeds the context budget")
                return result
            budget = min(
                2000,
                max(1, cfg.flush_threshold // 5),
                max(1, cfg.flush_threshold - tail_cost - 1),
                cfg.window_limit - tail_cost - system["token_count"] - 1,
                before - tail_cost - 1,
            )
            if budget <= 0:
                raise ValueError("Context too small for boot, summary and verbatim tail")
            flushed = SilentMemoryFlusher(self.tree.store).flush(older)
            text = self.tree.store.provider.summarize([t.content for t in older], budget)
            summary = self.tree.append("summary", text, tail_ids=[t.id for t in tail])
            after = summary.token_count + tail_cost
            result.update(
                flushed_items=flushed,
                tokens_after=after,
                tokens_freed=before - after,
                compacted=True,
                messages=[system] + [t.model_dump(mode="json") for t in [summary, *tail]],
            )
            return result
