"""Host loading and context delivery probes, separate from answer quality."""

import argparse
import json
import os
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from dream_mem import DreamMem
from dream_mem.adapters.install import manage

HERE = Path(__file__).parent


class Receiver(BaseHTTPRequestHandler):
    """Record the actual payload sent by a host. Acknowledge it without model inference."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.observed.append("uses port 6143" in json.dumps(body["messages"]))
        stream = body.get("stream")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.end_headers()
        obj = {
            "id": "chatcmpl-local",
            "object": "chat.completion.chunk" if stream else "chat.completion",
            "created": 1700000000,
            "model": body["model"],
        }
        msg = {"role": "assistant", "content": "Acknowledged."}
        if stream:
            for delta, reason in [(msg, None), ({}, "stop")]:
                self.wfile.write(
                    (
                        "data: "
                        + json.dumps(
                            dict(
                                **obj,
                                choices=[{"index": 0, "delta": delta, "finish_reason": reason}],
                            )
                        )
                        + "\n\n"
                    ).encode()
                )
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.wfile.write(
                json.dumps(
                    dict(**obj, choices=[{"index": 0, "message": msg, "finish_reason": "stop"}])
                ).encode()
            )


def run_native(args, root, http):
    ws = root / "ws"
    c = DreamMem(ws)
    c.write("The Atlas service uses port 6143.")
    profiles = {}
    for host in ["opencode", "pi", "hermes", "tinyagent", "openclaw"]:
        profile = root / host
        profiles[host] = profile / manage(host, home=profile, workspace=ws)["files"][0]
    output = {}

    def run(*cmd):
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
            cwd=root / "project",
            env=env,
        )
        if result.returncode:
            raise RuntimeError(result.stdout[-500:] + result.stderr[-700:])
        return result.stdout

    (root / "project").mkdir()
    env = dict(
        os.environ,
        HOME=str(root),
        PI_CODING_AGENT_DIR=str(root / "pi"),
        XDG_CONFIG_HOME=str(root),
        XDG_DATA_HOME=str(root / "data"),
        XDG_CACHE_HOME=str(root / "cache"),
        XDG_STATE_HOME=str(root / "state"),
        OPENCODE_CONFIG_DIR=str(root / "opencode"),
        OPENCODE_DISABLE_AUTOUPDATE="true",
        OPENCODE_DISABLE_DEFAULT_PLUGINS="true",
        OPENCODE_DISABLE_MODELS_FETCH="true",
        PI_SKIP_VERSION_CHECK="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        OPENCLAW_STATE_DIR=str(root / "openclaw"),
        OPENCLAW_CONFIG_PATH=str(root / "openclaw" / "openclaw.json"),
    )
    base = f"http://127.0.0.1:{http.server_port}/v1"
    (root / "pi" / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "local": {
                        "baseUrl": base,
                        "api": "openai-completions",
                        "apiKey": "local",
                        "models": [
                            {
                                "id": "local",
                                "name": "local",
                                "contextWindow": 16384,
                                "maxTokens": 1024,
                            }
                        ],
                    }
                }
            }
        )
    )
    (root / "opencode" / "opencode.json").write_text(
        json.dumps(
            {
                "provider": {
                    "local": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Local",
                        "options": {"baseURL": base, "apiKey": "local"},
                        "models": {"local": {"name": "local"}},
                    }
                }
            }
        )
    )
    for host, argv, word in [
        (
            "pi",
            [
                args.pi,
                "--provider",
                "local",
                "--model",
                "local",
                "--no-session",
                "--no-tools",
                "-p",
            ],
            "cilantro",
        ),
        ("opencode", [args.opencode, "run", "-m", "local/local", "--format", "json"], "basil"),
    ]:
        http.observed = []
        run(*argv, f"I prefer {word} for the Atlas service. Which port is it?")
        assert http.observed and http.observed[-1], (host, http.observed)
        assert word in c.search(word, alpha=0)[0].content
        output[host] = {
            "version": run(argv[0], "--version").strip().splitlines()[-1],
            "capture": True,
            "payloads_with_recall": http.observed,
        }
    if args.opencode_v2:
        http.observed = []
        run(
            args.opencode_v2,
            "run",
            "--standalone",
            "--format",
            "json",
            "-m",
            "local/local",
            "I prefer mandarin for the Atlas service. Which port is it?",
        )
        assert http.observed[-1] and c.search("mandarin", alpha=0)
        transcript = next(
            p for p in (ws / "sessions").glob("opencode-*.jsonl") if "mandarin" in p.read_text()
        )
        assert '"role":"assistant"' in transcript.read_text()
        output["opencode_v2"] = {
            "version": run(args.opencode_v2, "--version").strip(),
            "capture": True,
            "payloads_with_recall": http.observed,
        }
    os.environ["HERMES_HOME"] = str(root / "hermes")
    from agent.memory_manager import MemoryManager
    from plugins.memory import load_memory_provider

    p = load_memory_provider("dream-mem")
    assert p.name == "dream-mem"
    m = MemoryManager()
    m.add_provider(p)
    m.initialize_all(
        "one", platform="cli", hermes_home=os.environ["HERMES_HOME"], agent_context="primary"
    )
    msgs = [
        {"role": "user", "content": "I prefer turquoise for Hermes."},
        {"role": "assistant", "content": "OK"},
    ]
    m.sync_all(msgs[0]["content"], "OK", session_id="one", messages=msgs)
    assert m.flush_pending(timeout=30)
    m.on_pre_compress(msgs)
    m.on_session_end(msgs)
    assert "turquoise" in m.prefetch_all("Which color for Hermes?", session_id="two")
    m.shutdown_all()
    output["hermes"] = {"provider_loader": True, "manager_recall": True}
    from illustrated_agents.agent import TinyAgent
    from illustrated_agents.llm import Response
    from illustrated_agents.planning import ReAct
    from illustrated_agents.tools import Tools

    spec = spec_from_file_location("dream_memory", profiles["tinyagent"])
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    class Recorder:
        def generate(self, messages, tools=None):
            self.context = messages[0]["content"]
            return Response(content="Acknowledged.")

    model = Recorder()

    def tiny(task):
        TinyAgent(model, module.Memory(), Tools(), ReAct(max_steps=1), lambda *args: None).run(
            task
        )

    tiny("I prefer magenta for TinyAgent.")
    tiny("Which color for TinyAgent?")
    assert "magenta" in model.context
    output["tinyagent"] = {"two_agents": True, "recall": True}
    report = json.loads(run(args.openclaw, "plugins", "inspect", "dream-mem", "--json"))
    assert report["plugin"]["status"] == "loaded" and report["plugin"]["activated"]
    output["openclaw"] = {
        "manifest": True,
        "gateway_tested": False,
        **json.loads(
            run("node", HERE / "openclaw.mjs", args.openclaw_dist, profiles["openclaw"])
        ),
    }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--opencode-v2", type=lambda s: Path(s).absolute())
    for name in ("pi", "opencode", "openclaw", "openclaw-dist"):
        parser.add_argument("--" + name, type=lambda s: Path(s).absolute(), required=True)
    args = parser.parse_args()
    os.environ["DREAM_MEM_PROVIDER"] = "local"
    with (
        tempfile.TemporaryDirectory() as folder,
        ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as http,
    ):
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            report = run_native(args, Path(folder), http)
        finally:
            http.shutdown()
    print(report)
    (HERE / "results/native.json").write_text(json.dumps(report, indent=2) + "\n")
