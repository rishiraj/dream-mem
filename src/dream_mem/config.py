"""Workspace configuration. Secrets stay in process environment variables."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProviderConfig(Settings):
    name: Literal["local", "minilm", "openai", "openrouter", "ollama", "gemini"] = "local"
    base_url: str | None = None
    embedding_model: str | None = None
    chat_model: str | None = None
    timeout: float = Field(12, gt=0)
    retries: int = Field(2, ge=0, le=5)


class RetrievalConfig(Settings):
    alpha: float = Field(0.7, ge=0, le=1)
    decay_half_life_days: float = Field(30.0, gt=0)
    apply_decay_to_durable: bool = False
    mmr_lambda: float = Field(0.7, ge=0, le=1)
    top_k: int = Field(8, ge=1, le=200)


class DreamConfig(Settings):
    lookback_days: int = Field(7, ge=1, le=3650)
    promote_threshold: float = Field(0.56, ge=0, le=1)
    prune_threshold: float = Field(0.24, ge=0, le=1)
    similarity: float = Field(0.73, gt=0, le=1)

    @model_validator(mode="after")
    def thresholds(self) -> Self:
        if self.prune_threshold >= self.promote_threshold:
            raise ValueError("prune_threshold must be lower than promote_threshold")
        return self


class WorkspaceConfig(Settings):
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    dream: DreamConfig = Field(default_factory=DreamConfig)
    window_limit: int = Field(200_000, gt=0)
    flush_threshold: int = Field(180_000, gt=0)
    keep_recent_tokens: int = Field(20_000, ge=0)
    notify_threshold: float = Field(0.7, gt=0, le=1)
    min_tool_calls: int = Field(10, ge=1)

    @model_validator(mode="after")
    def budget(self) -> Self:
        if not self.keep_recent_tokens < self.flush_threshold <= self.window_limit:
            raise ValueError("Expected keep_recent_tokens < flush_threshold <= window_limit")
        return self

    @classmethod
    def load(cls, path: Path):
        return (
            cls.model_validate(yaml.safe_load(path.read_text("utf-8")) or {})
            if path.exists()
            else cls()
        )

    def dump(self):
        return yaml.safe_dump(self.model_dump(), sort_keys=False)
