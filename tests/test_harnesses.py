import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from dream_mem import DreamMem
from dream_mem.adapters.install import manage
from dream_mem.adapters.tinyagent import DreamMemory
from dream_mem.bridge import HOSTS, Bridge
from dream_mem.cli import app
from dream_mem.facts import conflict
from dream_mem.models import now


@pytest.mark.parametrize(
    "old,new,should",
    [
        ("I prefer Python for data science.", "I now prefer Ruby for scripts.", False),
        ("I prefer Rust for workers.", "I now prefer Go for workers.", True),
        ("I prefer short diffs.", "I now prefer detailed technical explanations.", False),
        ("The API uses FastAPI.", "The web site now uses Flask.", False),
        ("The backend uses unittest.", "The backend switched from unittest to pytest.", True),
        ("The frontend uses Jest.", "The backend uses pytest.", False),
        ("I prefer npm.", "I prefer pnpm.", False),
        ("The server uses Postgres.", "The server now uses PostgreSQL.", False),
        ("I use vim.", "I might switch to Neovim now.", False),
        ("I use vim.", "I now use VS Code.", True),
        ("I prefer pytest.", "I now use Jest and Vitest.", False),
        ("I use pytest.", "I no longer use unittest.", False),
        ("I use pytest.", "Should I switch to unittest now?", False),
        ("I prefer unittest for the test runner.", "We switched to pytest everywhere.", True),
    ],
)
def test_settings(old, new, should):
    assert conflict(old, new) == should


def test_false_supersession_review_and_old_daily_suppression(client):
    for fact in [
        "The backend uses unittest.",
        "The frontend uses Vitest.",
        "I prefer Python for scripts.",
        "I prefer Rust for networking.",
    ]:
        client.write(fact)
    client.dream()
    client.write("The backend now uses pytest.")
    client.write("I now prefer Ruby for scripts.")
    client.write("The frontend uses Jest.")
    result = client.dream()
    assert len(result.superseded_items) == 2
    assert result.deep_stats["needs_review"][0]["reason"] == "no explicit update"
    ctx = client.boot_context()["context"]
    assert "Vitest" in ctx and "Rust" in ctx and "Ruby" in ctx and "pytest" in ctx
    assert not client.search("unittest", alpha=0)
    assert "unittest" in next((client.workspace / "memory").glob("*.md")).read_text()
    assert client.dream().markdown_diffs == {}


@pytest.mark.parametrize("host", HOSTS)
def test_capture_replay_redaction_and_scope_pin(tmp_path, host):
    c = DreamMem(tmp_path)
    c.write("My private codename is XLOOP960.", target="user")
    b = Bridge(tmp_path, host, "group:red")
    event = {
        "session": "../../external/thread",
        "action": "checkpoint",
        "messages": [
            {"id": "1", "role": "system", "content": "XLOOP960"},
            {"id": "2", "role": "user", "content": "I prefer tabular output for red."},
            {
                "id": "3",
                "role": "assistant",
                "content": "I prefer invented facts.",
                "tool_calls": [
                    {
                        "id": "q",
                        "function": {
                            "name": "read",
                            "arguments": '{"path":"a","auth":"kept-out"}',
                        },
                    }
                ],
            },
            {
                "role": "toolResult",
                "toolCallId": "q",
                "content": [{"type": "text", "text": "api_key=xyz123"}],
                "isError": True,
            },
        ],
    }
    first = b.handle(event)
    assert first["flushed"] == 1 and first["captured"] == 3
    assert b.handle(event)["flushed"] == 0
    assert "tabular" in b.recall("output")
    assert "XLOOP960" not in b.recall("XLOOP960")
    tree = b.session(event["session"])
    assert tree.path.is_relative_to(tmp_path / "groups/red")
    text = tree.path.read_text()
    for term in ("kept-out", "xyz123", "XLOOP960"):
        assert term not in text
    assert tree.lineage()[-1].success is False
    with pytest.raises(PermissionError):
        b.handle(dict(event, scope="main"))
    assert not c.search("tabular", alpha=0)
    assert not b.client.search("invented", "group:red", alpha=0)


def test_branch_and_concurrent_retry(tmp_path):
    b = Bridge(tmp_path, "pi")
    one = {"id": "one", "role": "user", "content": "I prefer islands."}
    two = {"id": "two", "role": "assistant", "content": "Old branch."}
    three = {"id": "three", "role": "assistant", "content": "New branch."}
    ev = {"session": "fork", "action": "checkpoint", "messages": [one, two]}
    with ThreadPoolExecutor(2) as pool:
        assert sum(r["flushed"] for r in pool.map(b.handle, [ev, ev])) == 1
    b.handle(dict(ev, messages=[one, three]))
    tree = b.session("fork")
    assert len(tree.nodes()) == 3
    assert [n.content for n in tree.lineage()] == [one["content"], three["content"]]
    b.handle(ev)
    assert tree.lineage()[-1].content == two["content"]


def test_catch_up_dream_once(tmp_path):
    b = Bridge(tmp_path, "pi", mode="dream")
    b.client.write("I prefer a quiet office.", timestamp=now() - timedelta(days=1))
    for _ in range(2):
        b.handle({"action": "finish", "session": "today", "success": True})
    assert len(b.client.history()) == 1
    assert "quiet office" in b.client.boot_context()["context"]


def test_outcomes_and_preserve_good_version(client):
    def build(name, extra=False):
        tree = client.session(name)
        tree.append(
            "assistant",
            "",
            tool_calls=[
                {"name": "open", "id": "a", "arguments": {"path": "lib.py"}},
                {"name": "open", "id": "b", "arguments": {"path": "lib.py"}},
                {
                    "name": "check",
                    "exit_code": 0,
                    "arguments": {"command": "different" if extra else "verify"},
                },
                {"name": "never", "success": True, "id": "bad"},
                {"name": "unknown"},
            ],
        )
        for k in ("a", "b", "bad"):
            tree.append("tool", "result", tool_call_id=k, success=k != "bad")
        return client.skill_distill_trace(name, 5)

    first = build("good")
    body = client.skill_view(first["name"])
    assert first["steps"] == 2 and first["evidence"] == {
        "failed": 1,
        "unknown": 1,
        "duplicates": 1,
        "successful": 3,
    }
    assert "never" not in body and "verify" in body and "lib.py" in body
    assert build("mixed", True)["reason"] == "preserved previous procedure"
    assert client.skill_view(first["name"]) == body
    tree = client.session("unclear")
    tree.append("assistant", "", tool_calls=[{"name": "read"}, {"name": "edit"}])
    assert not client.skill_distill_trace("unclear", 2)["created"]


@pytest.mark.parametrize("host", HOSTS)
def test_reversible_connection(tmp_path, host):
    home = tmp_path / "profile"
    home.mkdir()
    path = home / ("config.yaml" if host == "hermes" else "openclaw.json")
    path.write_text('{"other": {"value": 75}}')
    args = {"home": home, "workspace": tmp_path / "memory"}
    first = manage(host, **args)
    assert first == manage(host, **args)
    for f in first["files"]:
        assert (home / f).exists()
    assert yaml.safe_load(path.read_text())["other"]["value"] == 75
    if host == "openclaw":
        cfg = json.loads(path.read_text())["plugins"]
        assert cfg["slots"]["memory"] == "dream-mem"
        assert cfg["entries"]["dream-mem"]["hooks"]["allowConversationAccess"]
    if host == "hermes":
        assert yaml.safe_load(path.read_text())["memory"]["provider"] == "dream-mem"
    manage(host, home, remove=True)
    assert not (home / first["files"][0]).exists()
    assert path.read_text() == '{"other": {"value": 75}}'


def test_connect_guardrails_and_cli(tmp_path):
    with pytest.raises(ValueError):
        manage("openclaw", tmp_path, scope="group:abc")
    with pytest.raises(ValueError):
        manage("pi", tmp_path, scope="group:../")
    runner = CliRunner()
    cmd = ["connect", "pi", "--home", str(tmp_path / "profile"), "-w", str(tmp_path / "memory")]
    result = runner.invoke(app, cmd)
    assert result.exit_code == 0, result.output
    file = tmp_path / "profile/extensions/dream-mem.ts"
    file.write_text("human edit")
    assert runner.invoke(app, cmd).exit_code != 0
    assert (
        runner.invoke(app, ["disconnect", "pi", "--home", str(tmp_path / "profile")]).exit_code
        != 0
    )
    assert file.read_text() == "human edit"


def test_tinyagent_native_and_react(tmp_path):
    memory = DreamMemory(tmp_path, session_id="t1")
    memory.add("system", "system")
    memory.add("user", "I prefer violet for illustrations.")
    memory.add("assistant", 'ACTION: {"tool":"lookup","kwargs":{"target":"workspace"}}')
    memory.add("user", "OBSERVATION: complete")
    memory.add(
        "assistant", "", tool_call={"function": {"name": "read", "arguments": "{}"}, "id": "r"}
    )
    memory.add("tool", "error")
    memory.add("assistant", '{"tool":"final_answer","kwargs":"ok"}')
    trace = memory.bridge.session("t1").lineage()
    assert [n.success for n in trace if n.role == "tool"] == [True, False]
    other = DreamMemory(tmp_path)
    other.add("user", "illustrations?")
    assert "violet" in other.get_messages()[0]["content"]
    assert other.messages[0]["content"] == "illustrations?"


@pytest.mark.skipif(not shutil.which("node"), reason="Node is optional for SDK-only users")
def test_installed_js_cold_worker_and_denied_audience(tmp_path):
    path = tmp_path / "profile"
    ws = tmp_path / "db"
    file = path / manage("openclaw", path, workspace=ws)["files"][0]
    event = {
        "host": "openclaw",
        "file": str(file),
        "session": "x",
        "rows": [{"role": "user", "content": "I prefer saffron tea."}],
        "queries": ["tea"],
    }

    def replay(**kwargs):
        return json.loads(
            subprocess.check_output(
                ["node", Path(__file__).parents[1] / "benchmarks/events.mjs"],
                input=json.dumps({**event, **kwargs}),
                text=True,
            )
        )

    assert replay(denied=True) == [""]
    assert "saffron" in replay()[0]
    assert len(next((ws / "sessions").glob("*.jsonl")).read_text().splitlines()) == 1


def test_trained_local_embedder_and_switch(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    import numpy as np

    ws = DreamMem(tmp_path)
    ws.write("The car needs repairs.")
    ws.write("Bread is baked in the oven.")
    monkeypatch.setenv("DREAM_MEM_PROVIDER", "minilm")
    local = DreamMem(tmp_path)
    docs = local.provider.embed(["car", "automobile", "banana"])
    assert docs.shape == (3, 384)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1)
    assert docs[0] @ docs[1] > docs[0] @ docs[2]
    assert "car" in local.search("broken automobile", alpha=1)[0].content
    with local.db.connect() as sql:
        assert local.store().guard.space(sql) == local.provider.signature
    assert "Bread" in ws.search("bread")[0].content
    with ws.db.connect() as sql:
        assert ws.store().guard.space(sql) == ws.provider.signature


def test_worker_outcome_json_and_redaction():
    from dream_mem.bridge import normalize, scrub

    for s in [
        "Authorization: Bearer privatevalue",
        '{"api_key":"privatevalue"}',
        "--password 'my privatevalue'",
        "access_token=privatevalue",
        "https://dev:privatevalue@localhost",
    ]:
        assert "privatevalue" not in scrub(s)
    assert normalize({"role": "tool", "content": '{"exit_code":0}'})["success"] is True
    assert normalize({"role": "tool", "content": '{"error":"bad"}'})["success"] is False
    assert normalize({"role": "tool", "content": "unclassified"})["success"] is None


def test_new_workspace_trained_cli(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    monkeypatch.delenv("DREAM_MEM_PROVIDER", raising=False)
    runner = CliRunner()
    path = tmp_path / "setup"
    for i in range(2):
        result = runner.invoke(app, ["init", "--trained", "-w", str(path)])
        assert result.exit_code == 0, (result.output, result.exception)
    assert DreamMem(path).config.provider.name == "minilm"
    assert runner.invoke(app, ["init", "-w", str(tmp_path)]).exit_code == 0
    assert runner.invoke(app, ["init", "--trained", "-w", str(tmp_path)]).exit_code != 0
    assert DreamMem(tmp_path).config.provider.name == "local"


def test_failed_session_ineligible_for_automatic_review(tmp_path):
    bridge = Bridge(tmp_path, "pi")
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": str(i), "name": "check", "success": True, "arguments": {"target": str(i)}}
                for i in range(12)
            ],
        }
    ]
    res = bridge.handle(
        {"action": "finish", "session": "bad", "messages": messages, "success": False}
    )
    assert res["review_queued"] is False
    assert not bridge.client.skill_list()


def test_upgrade_preserves_previous_sessions_and_memory(tmp_path):
    c = DreamMem(tmp_path)
    c.write("I prefer short releases.")
    c.session("earlier").append("user", "old")
    with c.db.connect() as sql:
        sql.execute("DROP TABLE capture_receipts")
        sql.execute("PRAGMA user_version=1")
    upgraded = DreamMem(tmp_path)
    assert upgraded.session("earlier").lineage()[0].content == "old"
    assert "short releases" in upgraded.search("releases")[0].content
    with upgraded.db.connect() as sql:
        assert sql.execute("PRAGMA user_version").fetchone()[0] == 2
        assert not upgraded.store().guard.receipts(sql, "earlier")


def test_distributed_benchmark_records_are_consistent():
    base = Path(__file__).parents[1] / "benchmarks/results"
    for name in ["matrix.json", "larger.json"]:
        data = json.loads((base / name).read_text())
        assert {(c["host"], c["mode"]) for c in data["cases"]} == {
            (h, m) for h in HOSTS for m in ["native", "retrieval", "dream", "skills"]
        }
        requests = set()
        for c in data["cases"]:
            assert len(c["questions"]) == 16
            for q in c["questions"]:
                requests.add(q["request"])
                assert q["usage"]["prompt_tokens"] > 0 and q["usage"]["completion_tokens"] >= 0
                assert q["hit"] == (q["target"].casefold() in q["context"].casefold())
                assert q["correct"] == (
                    q["output"].strip(" \n\t.,'\"`*").casefold() == q["target"].casefold()
                )
        assert len(requests) == data["unique_requests"]
