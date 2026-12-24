"""Public Python SDK. Create a pinned client for every untrusted agent."""

import yaml

from . import dreamer, heartbeat, retrieval, skills
from .compactor import ContextCompactor, SessionTree
from .config import DreamConfig, RetrievalConfig, WorkspaceConfig
from .models import Scope, tokens
from .providers import make_provider
from .storage.db import Database, safe_path
from .storage.markdown_store import MarkdownStore, atomic_write
from .storage.scope_guard import ScopeGuard


class DreamMem:
    def __init__(
        self, workspace=".dream-mem", config: WorkspaceConfig | None = None, *, bound_scope=None
    ):
        self.bound_scope = str(Scope(bound_scope)) if bound_scope is not None else None
        self.db = Database(workspace)
        self.workspace = self.db.root
        with self.db.lock:
            path = safe_path(self.workspace, "dream_mem.yaml")
            self.config = config or WorkspaceConfig.load(path)
            if not path.exists():
                atomic_write(path, self.config.dump())
            self.provider = make_provider(self.config.provider)
            self.store(self.bound_scope or "main").scaffold()

    def store(self, scope="main"):
        scope = Scope(scope)
        if self.bound_scope is not None and scope != self.bound_scope:
            raise PermissionError("Scope is pinned by the host")
        return MarkdownStore(ScopeGuard(self.db, scope), self.provider)

    def sync_workspace(self, scope="main"):
        return self.store(scope).sync_workspace()

    def memory_write(self, content, scope="main", target="daily", tags=(), **kwargs):
        return self.store(scope).write(content, target, tags, **kwargs)

    write = memory_write

    def memory_search(
        self,
        query,
        scope="main",
        top_k=None,
        alpha=None,
        mmr_lambda=None,
        decay_days=None,
        *,
        at=None,
        record=True,
    ):
        overrides = {
            "top_k": top_k,
            "alpha": alpha,
            "mmr_lambda": mmr_lambda,
            "decay_half_life_days": decay_days,
        }
        cfg = RetrievalConfig.model_validate(
            self.config.retrieval.model_dump()
            | {k: v for k, v in overrides.items() if v is not None}
        )
        return retrieval.search(self.store(scope), query, cfg, at=at, record=record)

    search = memory_search

    def memory_boot_context(self, scope="main", include_skills_index=True):
        with self.db.lock:
            store = self.store(scope)
            store.sync_workspace()
            files = {
                name: store.read(name)
                for name in ["AGENTS.md", "MEMORY.md"] + (["USER.md"] if store.guard.main else [])
            }
            index = (
                skills.get_skill_index(store) if include_skills_index and store.guard.main else []
            )
            context = "\n".join(files.values())
            if index:
                context += "\n## Available skills\n" + yaml.safe_dump(
                    index, sort_keys=False, allow_unicode=True
                )
            return {
                "scope": scope,
                "files": files,
                "skills": index,
                "context": context,
                "token_count": tokens(context),
            }

    boot_context = memory_boot_context

    def session(self, session_id, scope="main"):
        return SessionTree(self.store(scope), session_id)

    def memory_flush_and_compact(self, session_id, scope="main", force=False):
        return ContextCompactor(
            self.session(session_id, scope), self.config, self.boot_context(scope)
        ).compact(force)

    compact = memory_flush_and_compact

    def memory_dream(self, scope="main", dry_run=False, lookback_days=None, *, emit=None):
        params = self.config.dream.model_dump()
        if lookback_days is not None:
            params["lookback_days"] = lookback_days
        return dreamer.dream(self.store(scope), DreamConfig.model_validate(params), dry_run, emit)

    dream = memory_dream

    def history(self, scope="main", limit=20):
        return self.store(scope).guard.history(limit)

    def skill_list(self):
        return skills.get_skill_index(self.store())

    get_skill_index = skill_list

    def skill_view(self, name):
        return skills.skill_view(self.store(), name)

    def skill_distill_trace(self, session_id, min_tool_calls=None):
        return skills.review_trace_for_skill(
            self.session(session_id),
            self.config.min_tool_calls if min_tool_calls is None else min_tool_calls,
        )

    def complete_session(self, session_id, scope="main"):
        tree = self.session(session_id, scope)
        if tree.store.guard.main:
            return skills.schedule_review(tree, self.config.min_tool_calls)

    def heartbeat_check(self, events, scope="main", *, at=None):
        return heartbeat.evaluate(self.store(scope), events, self.config.notify_threshold, at=at)
