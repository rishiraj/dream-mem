"""Shared wire types for the SDK, API, and MCP tools."""

import re
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def now():
    return datetime.now(UTC)


def uid(prefix="m"):
    return f"{prefix}_{uuid4().hex[:16]}"


def tokens(text: str):
    """Deterministic estimate, including the cost of non-ASCII and punctuation."""
    return max((len(text.encode()) + 3) // 4, len(re.findall(r"\w+|[^\s\w]", text)))


class Scope(str):
    def __new__(cls, value="main"):
        if not isinstance(value, str) or not re.fullmatch(
            r"main|group:[a-z0-9][a-z0-9_-]{0,63}", value
        ):
            raise ValueError("Expected main or group:<lowercase-id>")
        return super().__new__(cls, value)


class MemoryChunk(BaseModel):
    id: str
    scope: str
    source_file: str
    source_type: Literal["daily", "user", "memory", "agents", "skill"]
    line_start: int
    line_end: int
    content: str
    content_hash: str
    created_at: datetime
    updated_at: datetime
    salience: float = 0.5
    retrieval_count: int = 0
    archived: bool = False
    embedding: bytes = b""


class SearchHit(BaseModel):
    id: str
    content: str
    scope: str
    source_file: str
    line_range: tuple[int, int]
    vec_score: float
    bm25_score: float
    hybrid_score: float
    age_days: float
    decay_factor: float
    decayed_score: float
    mmr_penalty: float
    mmr_score: float
    final_rank: int


class SessionNode(BaseModel):
    id: str = Field(default_factory=lambda: uid("n"))
    parent_id: str | None = None
    role: Literal["system", "user", "assistant", "tool", "summary"]
    content: str
    tool_calls: list[dict] = Field(default_factory=list)
    token_count: int = Field(ge=0)
    timestamp: datetime = Field(default_factory=now)
    # A summary references the original tail without copying or reparenting raw turns.
    event_key: str | None = None
    tool_call_id: str | None = None
    success: bool | None = None
    tail_ids: list[str] = Field(default_factory=list)


class LightItem(BaseModel):
    id: str
    content: str
    source_file: str
    line: int
    recurrence: float
    recency: float
    durability: float
    retrieval_hits: int
    score: float
    decision: Literal["CANDIDATE_PROMOTE", "KEEP_DAILY", "CANDIDATE_PRUNE"]


class LightSleepReport(BaseModel):
    entries: list[LightItem]
    counts: dict[str, int]


class DreamRunRecord(BaseModel):
    run_id: str = Field(default_factory=lambda: uid("dream"))
    scope: str
    started_at: datetime = Field(default_factory=now)
    dry_run: bool = False
    light_stats: LightSleepReport
    deep_stats: dict
    rem_stats: dict
    pruned_items: list[dict]
    promoted_items: list[dict]
    superseded_items: list[dict]
    markdown_diffs: dict[str, str]


DreamReport = DreamRunRecord


class SkillMeta(BaseModel):
    name: str
    description: str
    triggers: list[str] = Field(default_factory=list)


class HeartbeatEvent(BaseModel):
    title: str = Field(min_length=1, max_length=1024)
    body: str = ""
    urgency: float | None = Field(None, ge=0, le=1)
    timestamp: datetime = Field(default_factory=now)
