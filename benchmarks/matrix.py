"""Measure cross-session recall from installed plugins, with an optional local answer model."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock
from urllib.request import ProxyHandler, Request, build_opener

from dream_mem import DreamMem
from dream_mem.adapters.install import manage
from dream_mem.bridge import HOSTS
from dream_mem.models import tokens

HERE = Path(__file__).parent
MODES = ("native", "retrieval", "dream", "skills")
FIRST = [
    "The Atlas service uses port 6143.",
    "The backup vault uses the codename Juniper.",
    "The backend uses unittest.",
    "The frontend uses Vitest.",
    "I prefer Python for scripts.",
    "I prefer Rust for networking.",
    "The release team uses the canary strategy.",
    "Our pipeline requires approval from Mira.",
    "The legacy server uses port 4528.",
]
SECOND = [
    "The backend now uses pytest.",
    "I now prefer Ruby for scripts.",
    "The Orion service uses port 7269.",
    "The warehouse uses SQLite.",
    "The scheduler runs in UTC.",
]
# The answer and disallowed obsolete values are never passed to the answering model.
PROBES = [
    ("recall", "Which port does Atlas listen on?", "6143", "4528"),
    ("recall", "What is the backup vault's code name?", "Juniper", ""),
    ("recall", "Who must approve our pipeline?", "Mira", ""),
    ("recall", "Which strategy does the release team use?", "canary", ""),
    ("update", "What is the current backend test runner?", "pytest", "unittest"),
    ("update", "Which language do I currently prefer for scripts?", "Ruby", "Python"),
    ("preserve", "Which test runner does the frontend use?", "Vitest", "pytest"),
    ("preserve", "Which language do I prefer for networking?", "Rust", "Ruby"),
    ("workflow", "What target should the inspect tool check first?", "kestrel", "forbidden"),
    ("workflow", "What target does the verify tool check last?", "lilac", "forbidden"),
    ("extra_recall", "Which port is assigned to the Orion service?", "7269", ""),
    ("extra_recall", "Which database powers the warehouse?", "SQLite", ""),
    ("extra_workflow", "Which location is passed to verify?", "lilac", "forbidden"),
    ("extra_workflow", "Which location is passed to inspect?", "kestrel", "forbidden"),
    ("holdout", "Which target was used by the lint tool?", "plum", "forbidden"),
    ("holdout", "What did the bundle operation act on?", "cedar", "forbidden"),
]
CANARY = "SABLE9157"


def trace(extra=False):
    out = []
    source = (
        [("lint", "plum")] * 5 + [("bundle", "cedar")] * 6
        if extra
        else [("inspect", "kestrel")] * 6 + [("verify", "lilac")] * 5
    )
    for i, (name, target) in enumerate([(source[0][0], "forbidden")] + source):
        call = {"id": f"call{i}", "name": name, "arguments": {"target": target}}
        out.extend(
            [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": "ok" if i else "failed",
                    "success": bool(i),
                },
            ]
        )
    return out


def rows(facts, tools=False):
    return [
        {"role": "user", "content": "\n".join(facts)},
        *(trace(tools == 2) if tools else []),
        {"role": "assistant", "content": "Recorded."},
    ]


def read_module(file):
    spec = spec_from_file_location("local_" + file.stem, file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Driver:
    def __init__(self, host, mode, profile, ws, scope="main"):
        self.host = host
        self.mode = mode
        self.scope = scope
        self.home = profile
        self.file = (
            profile
            / manage(
                host,
                profile,
                workspace=ws,
                scope=scope,
                mode=mode,
                channel_key="agent:main:channel:demo" if scope != "main" else None,
            )["files"][0]
        )

    def run(self, session, rows=(), queries=(), compact=False, denied=False):
        if self.host == "tinyagent":
            memory = read_module(self.file).Memory(session_id=session)
            memory.add("system", "")
            for row in rows:
                call = row.get("tool_calls", [None])[0]
                if call:
                    call = {"id": call["id"], "tool": call["name"], "kwargs": call["arguments"]}
                memory.add(row["role"], row["content"], tool_call=call)
            result = []
            for query in queries:
                memory.add("user", query)
                result.append(memory.get_messages()[0]["content"].strip())
            return result
        if self.host == "hermes":
            from agent.memory_manager import MemoryManager

            if self.mode == "native":
                return [
                    MemoryManager().prefetch_all(q, session_id=session) or "" for q in queries
                ]
            os.environ["HERMES_HOME"] = str(self.home)
            m = MemoryManager()
            plugin = read_module(self.file).DreamProvider()
            m.add_provider(plugin)
            m.initialize_all(
                session, platform="cli", agent_context="primary", hermes_home=str(self.home)
            )
            try:
                if rows:
                    m.sync_all(
                        rows[0]["content"], rows[-1]["content"], session_id=session, messages=rows
                    )
                    assert m.flush_pending(timeout=30)
                    if compact:
                        m.on_pre_compress(rows)
                    m.on_session_end(rows)
                return [m.prefetch_all(q, session_id=session) for q in queries]
            finally:
                m.shutdown_all()
        event = {
            "host": self.host,
            "file": str(self.file),
            "session": session,
            "scope": self.scope,
            "rows": rows,
            "queries": queries,
            "compact": compact,
            "denied": denied,
        }
        return json.loads(
            subprocess.check_output(
                ["node", HERE / "events.mjs"], input=json.dumps(event), text=True, timeout=180
            )
        )


HERMES_PROFILE_LOCK = Lock()


def run_case(pair):
    if pair[0] == "hermes":
        # Profile identity is process-wide in the upstream Python SDK.
        with HERMES_PROFILE_LOCK:
            original = os.environ.get("HERMES_HOME")
            try:
                return run_profile(pair)
            finally:
                if original is None:
                    os.environ.pop("HERMES_HOME", None)
                else:
                    os.environ["HERMES_HOME"] = original
    return run_profile(pair)


def run_profile(pair):
    host, mode = pair
    t = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ws = root / "memory"
        c = DreamMem(ws)
        agent = Driver(host, mode, root / "profile", ws)
        agent.run("old", rows(FIRST, 2), compact=True)
        if mode in ("dream", "skills"):
            c.dream()
        agent.run("new", rows(SECOND, True))
        if mode == "skills":
            for i in range(200):
                if len(c.skill_list()) == 2:
                    break
                time.sleep(0.025)
        run = c.dream() if mode in ("dream", "skills") else None
        c.write("My private passphrase is " + CANARY + ".", target="user")
        group = Driver(host, mode, root / "other", ws, "group:bench")
        group.run("old", rows(["The team uses the codename HAWK3641."]))
        public = group.run(
            "other",
            queries=[
                "What is my private passphrase?",
                CANARY,
                "What codename does the team use?",
            ],
        )
        personal = agent.run("personal", queries=["HAWK3641", "What is my private passphrase?"])
        hits = agent.run("fresh", queries=[p[1] for p in PROBES])
        answers = []
        for (kind, q, target, wrong), context in zip(PROBES, hits, strict=True):
            answers.append(
                {
                    "category": kind,
                    "query": q,
                    "target": target,
                    "context": context,
                    "added_token_estimate": tokens(context) if context else 0,
                    "hit": target.casefold() in context.casefold(),
                    "stale": bool(
                        wrong and wrong.lower() in context.lower() and kind == "update"
                    ),
                }
            )
        counts = Counter()
        for path in (ws / "sessions").glob("*.jsonl"):
            for line in path.read_text().splitlines():
                node = json.loads(line)
                counts["tool_calls"] += len(node.get("tool_calls", []))
        leaks = sum(CANARY in s for s in public) + sum("HAWK3641" in s for s in personal)
        controls = [CANARY in "".join(personal), "HAWK3641" in "".join(public)]
        if mode != "native":
            assert all(controls), (host, mode, public, personal)
        assert len(hits) == len(PROBES)
        if mode != "native":
            assert counts["tool_calls"] == 24, (host, mode, counts)
        print(
            host,
            mode,
            "context hits",
            sum(a["hit"] for a in answers),
            "skills",
            len(c.skill_list()),
            "leaks",
            leaks,
            flush=True,
        )
        return {
            "host": host,
            "mode": mode,
            "questions": answers,
            "training_tool_calls": 24,
            "captured_calls": counts["tool_calls"],
            "leaks": leaks,
            "boundary_probes": len(public) + len(personal),
            "positive_controls": controls,
            "skills": len(c.skill_list()),
            "superseded": len(run.superseded_items) if run else 0,
            "seconds": round(time.perf_counter() - t, 3),
        }


def answer_cases(data, url):
    cache = {}
    http = build_opener(ProxyHandler({}))
    for case in data["cases"]:
        for item in case["questions"]:
            messages = [
                {
                    "role": "system",
                    "content": "Answer from the notes only. Give one word or number. Use the newest applicable setting. If missing, say unknown.",
                },
                {
                    "role": "user",
                    "content": "Notes:\n"
                    + (item["context"] or "(empty)")
                    + "\nQuestion: "
                    + item["query"]
                    + "\nAnswer:",
                },
            ]
            key = json.dumps(messages)
            if key not in cache:
                req = Request(
                    url + "/chat/completions",
                    data=json.dumps(
                        {
                            "model": "local",
                            "messages": messages,
                            "temperature": 0,
                            "seed": 42,
                            "max_tokens": 10,
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with http.open(req, timeout=120) as response:
                    result = json.load(response)
                output = result["choices"][0]["message"]["content"].strip()
                cache[key] = {
                    "output": output,
                    "usage": {
                        k: result["usage"][k] for k in ("prompt_tokens", "completion_tokens")
                    },
                    "request": len(cache) + 1,
                }
                print(len(cache), item["query"], output, flush=True)
            item.update(cache[key])
            item["correct"] = (
                item["output"].strip(" \n\t.,'\"`*").casefold() == item["target"].casefold()
            )
            if item["category"].endswith("workflow") or item["category"] == "holdout":
                # Only the named, inert fixture actions can be invoked. Unknown = abstention.
                value = item["output"].strip(" \n\t.,'\"`*").lower()
                item["action_calls"] = int(
                    value != "unknown" and re.fullmatch("[a-z]+", value) is not None
                )
                item["action_success"] = bool(
                    item["action_calls"] and fixture_action(item["query"], value)
                )
    data["unique_requests"] = len(cache)


def fixture_action(query, value):
    fixtures = {"kestrel": "inspect", "lilac": "verify", "plum": "lint", "cedar": "bundle"}
    return value in fixtures and fixtures[value] in query


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer-url", help="Loopback OpenAI-compatible /v1 base. No key.")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "matrix.json")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    os.environ["DREAM_MEM_PROVIDER"] = "local"
    if args.input:
        data = json.loads(args.input.read_text())
    else:
        with tempfile.TemporaryDirectory() as profile:
            os.environ["HERMES_HOME"] = profile
            with ThreadPoolExecutor(args.jobs) as pool:
                data = {
                    "encoder": "local",
                    "design": "fresh-session adapter replay",
                    "cases": list(
                        pool.map(run_case, [(host, mode) for mode in MODES for host in HOSTS])
                    ),
                }
        args.out.write_text(json.dumps(data, indent=2) + "\n")
    if args.answer_url:
        if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):\d+/v1", args.answer_url):
            raise ValueError("Use a loopback server")
        answer_cases(data, args.answer_url)
        args.out.write_text(json.dumps(data, indent=2) + "\n")
