import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from dream_mem import DreamMem
from dream_mem.cli import app
from dream_mem.mcp_server import MemoryTools, create_mcp
from dream_mem.seed import seed
from dream_mem.server.app import create_app


def test_tools(client):
    seed(client)
    tools = MemoryTools(client)
    assert tools.memory_boot_context()["token_count"] > 0
    assert tools.memory_write("I prefer violet")["content"] == "I prefer violet"
    assert tools.memory_search("violet")[0]["final_rank"] == 1
    assert "markdown_diffs" in tools.memory_dream(dry_run=True)
    assert tools.memory_flush_and_compact("new")["tokens_freed"] == 0
    assert set(tools.skill_list()[0]) == {"name", "description"}
    assert "Verify" in tools.skill_view("review-schema")
    assert tools.skill_distill_trace("release-review")["created"]
    assert tools.heartbeat_check([{"title": "urgent email"}])["decision"] == "ALERT"
    server = create_mcp(client)
    registered = asyncio.run(server.list_tools())
    assert len(registered) == 9 and all(t.inputSchema["type"] == "object" for t in registered)
    assert "violet" in str(asyncio.run(server.call_tool("memory_search", {"query": "violet"})))


def test_pinned_mcp_and_rest(tmp_path):
    owner = DreamMem(tmp_path)
    owner.write("ZEPHYR private", target="user")
    scope = "group:eng"
    group = DreamMem(tmp_path, bound_scope=scope)
    tools = MemoryTools(group)
    with pytest.raises(PermissionError):
        tools.memory_search("ZEPHYR")
    with pytest.raises(PermissionError):
        tools.skill_list()
    with pytest.raises(PermissionError):
        tools.memory_write("test", scope, "user")
    assert "ZEPHYR" not in str(tools.memory_boot_context(scope))
    with TestClient(create_app(client=group)) as api:
        for path in (
            "/",
            "/api/skills",
            "/api/heartbeat",
            "/api/status",
            "/api/files",
            "/api/boot",
        ):
            assert api.get(path).status_code == 403
        assert api.post("/api/privacy-test", json={"query": "ZEPHYR"}).status_code == 403
        assert api.get("/api/status", params={"scope": scope}).status_code == 200
        assert (
            api.get("/api/files", params={"scope": scope, "path": "USER.md"}).status_code == 400
        )
        assert "ZEPHYR" not in api.post("/api/dream", json={"scope": scope}).text


def test_api(client):
    seed(client)
    with TestClient(create_app(client=client)) as api:
        assert "Dream Cycle Studio" in api.get("/").text
        assert api.get("/api/status").json()["active_chunks"] >= 70
        assert "MEMORY.md" in api.get("/api/files").json()
        assert api.get("/api/skills").json()[0]["tokens"] < 50
        assert api.get("/api/heartbeat").json()["events"]
        assert api.post("/api/skills", json={}).json()["tool_calls"] == 12
        assert (
            api.post("/api/heartbeat", json={"events": [{"title": "urgent email"}]}).json()[
                "decision"
            ]
            == "ALERT"
        )
        body = {"query": "flight"}
        assert api.get("/api/search", params=body).json()[0]["vec_score"] > 0
        proof = api.post("/api/privacy-test", json=body).json()
        assert (
            "18:45" in str(proof["main"])
            and "18:45" not in str(proof["group"])
            and proof["leaked_hits"] == 0
        )
        file = api.get("/api/files?path=MEMORY.md").json()
        file["content"] += "\n- SparkleDelta\n"
        assert api.put("/api/files", json=file).status_code == 200
        assert api.put("/api/files", json=file).status_code == 409
        assert (
            api.post("/api/search", json={"query": "SparkleDelta"}).json()[0]["content"]
            == "SparkleDelta"
        )
        assert api.post("/api/dream", json={"dry_run": True}).json()["pruned_items"]
        assert not api.get("/api/dream").json()
        events = api.post("/api/dream/stream", json={})
        assert events.headers["content-type"].startswith("text/event-stream")
        assert [s for s in events.text.splitlines() if s.startswith("event:")] == [
            "event: light",
            "event: deep",
            "event: rem",
        ]
        assert len(api.get("/api/dream").json()) == 1
        assert (
            api.post(
                "/api/write",
                json={"content": "new note"},
                headers={"origin": "https://elsewhere.test"},
            ).status_code
            == 403
        )
        assert api.post("/api/write", json={"content": "new note"}).status_code == 200
        assert (
            api.post(
                "/api/sessions/foo/turn", json={"role": "user", "content": "hello"}
            ).status_code
            == 200
        )
        assert api.get("/api/sessions/foo").json()[0]["role"] == "user"
        assert api.post("/api/sessions/foo/compact", json={}).json()["compacted"] is False


def test_cli(tmp_path):
    runner = CliRunner()
    file = tmp_path / "events.json"
    file.write_text(json.dumps([{"title": "failing prod alerts"}]))
    for args, expected in [
        (["init"], "Ready"),
        (["seed"], "release-review"),
        (["ingest", "I prefer Pyright", "--tags", "typing,tools"], "Pyright"),
        (["search", "Pyright", "--explain"], "Pyright"),
        (["dream", "--dry-run"], "Preview"),
        (["skills", "list"], "review-schema"),
        (["heartbeat", "check", "--events-file", str(file)], "ALERT"),
        (["dream"], "REM"),
        (["diff"], "USER.md"),
        (["compact", "--session", "other"], "tokens_before"),
        (["skills", "distill", "--session", "release-review"], "created"),
    ]:
        result = runner.invoke(app, [*args, "--workspace", str(tmp_path)])
        assert result.exit_code == 0, (args, result.output, result.exception)
        assert expected in result.output


def test_ingest_respects_workspace_scope(tmp_path, client):
    client.write("Main private file", target="user")
    result = CliRunner().invoke(
        app, ["ingest", str(tmp_path / "USER.md"), "--scope", "group:eng", "-w", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert "Main private file" not in str(client.search("private", "group:eng"))
