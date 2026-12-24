import pytest

from dream_mem.providers.local import LocalDeterministicProvider
from dream_mem.storage.db import Database
from dream_mem.storage.markdown_store import MarkdownStore
from dream_mem.storage.scope_guard import ScopeGuard


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("DREAM_MEM_PROVIDER", "local")


@pytest.fixture
def store(tmp_path):
    store = MarkdownStore(ScopeGuard(Database(tmp_path), "main"), LocalDeterministicProvider())
    store.scaffold()
    return store


@pytest.fixture
def client(tmp_path):
    from dream_mem import DreamMem
    from dream_mem.config import WorkspaceConfig

    return DreamMem(
        tmp_path, WorkspaceConfig(window_limit=400, flush_threshold=320, keep_recent_tokens=80)
    )
