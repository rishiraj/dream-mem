"""Install self-contained native adapters in a dedicated host profile."""

import json
import os
import sys
from pathlib import Path

import yaml
from filelock import FileLock

from ..bridge import HOSTS
from ..client import DreamMem
from ..storage.markdown_store import atomic_write
from ..storage.scope_guard import digest

SOURCE = Path(__file__).parent


def profile(host, home=None):
    if host not in HOSTS:
        raise ValueError("Choose " + ", ".join(HOSTS))
    roots = {
        "pi": os.getenv("PI_CODING_AGENT_DIR", "~/.pi/agent"),
        "opencode": os.getenv(
            "OPENCODE_CONFIG_DIR",
            str(Path(os.getenv("XDG_CONFIG_HOME", "~/.config")) / "opencode"),
        ),
        "openclaw": os.getenv("OPENCLAW_STATE_DIR", "~/.openclaw"),
        "hermes": os.getenv("HERMES_HOME", "~/.hermes"),
        "tinyagent": ".",
    }
    return Path(home or roots[host]).expanduser().resolve()


def safe(root, name):
    path = root / name
    if not path.resolve().is_relative_to(root) or path.resolve() != path:
        raise ValueError("Use a profile without linked files")
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Unsafe destination")
    return path


def load(path):
    return path.read_bytes().decode() if path.exists() else None


def dumps(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def render(host, config, replace=False):
    home = Path(config["home"])

    def source(name):
        return (SOURCE / name).read_text(encoding="utf8")

    if host == "tinyagent":
        return {
            "dream_memory.py": '"""Created by dream-mem connect tinyagent."""\nfrom functools import partial\nfrom dream_mem.adapters.tinyagent import DreamMemory\n\nMemory = partial(DreamMemory, workspace={!r}, scope={!r}, mode={!r})\n'.format(
                config["workspace"], config["scope"], config["mode"]
            )
        }
    if host == "hermes":
        config_text = load(safe(home, "config.yaml")) or ""
        cfg = yaml.safe_load(config_text) or {}
        if not isinstance(cfg, dict) or not isinstance(cfg.get("memory", {}), dict):
            raise ValueError("Expected mapping in config.yaml")
        section = cfg.setdefault("memory", {})
        if (
            section.get("provider") not in (None, "", "none", "builtin", "dream-mem")
            and not replace
        ):
            raise ValueError(
                "A memory provider is already selected. Pass --replace to back it up and switch."
            )
        section["provider"] = "dream-mem"
        return {
            "plugins/dream-mem/__init__.py": source("hermes.tmpl").replace(
                "__DREAM_CONFIG__", repr(json.dumps(config))
            ),
            "plugins/dream-mem/plugin.yaml": "name: dream-mem\nversion: 0.2.0\ndescription: Scoped local Markdown memory provider\n",
            "config.yaml": yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        }
    module = (
        source("common.mjs").replace("__DREAM_CONFIG__", json.dumps(config))
        + "\n"
        + source(host + ".mjs")
    )
    if host == "pi":
        return {"extensions/dream-mem.ts": module}
    if host == "opencode":
        return {"plugins/dream-mem.js": module}
    text = load(safe(home, "openclaw.json")) or "{}"
    try:
        cfg = json.loads(text)
    except ValueError:
        try:
            import json5
        except ImportError as exc:
            raise ValueError(
                "Install json5 to edit an OpenClaw profile containing comments"
            ) from exc
        cfg = json5.loads(text, allow_duplicate_keys=False)
    plugins = cfg.setdefault("plugins", {})
    if plugins.get("enabled") is False or "dream-mem" in plugins.get("deny", []):
        raise ValueError("This profile disables the plugin")
    if "allow" in plugins and plugins["allow"] and "dream-mem" not in plugins["allow"]:
        plugins["allow"].append("dream-mem")
    slots = plugins.setdefault("slots", {})
    if slots.get("memory") not in ("memory-core", "dream-mem", "none", None) and not replace:
        raise ValueError("A memory plugin is already selected. Use --replace to switch.")
    slots["memory"] = "dream-mem"
    entry = plugins.setdefault("entries", {}).setdefault("dream-mem", {})
    if entry.get("enabled") is False:
        raise ValueError("This profile disables the plugin")
    entry["enabled"] = True
    policy = entry.setdefault("hooks", {})
    for option in ("allowPromptModification", "allowConversationAccess"):
        if policy.get(option) is False:
            raise ValueError("This profile explicitly denies " + option)
        policy[option] = True
    return {
        "extensions/dream-mem/index.mjs": module,
        "extensions/dream-mem/openclaw.plugin.json": source("openclaw.plugin.json"),
        "extensions/dream-mem/package.json": dumps(
            {
                "name": "dream-mem",
                "version": "0.2.0",
                "type": "module",
                "openclaw": {"extensions": ["./index.mjs"]},
            }
        ),
        "openclaw.json": dumps(cfg),
    }


def apply(root, changes):
    original = {}
    try:
        for name, value in changes.items():
            path = safe(root, name)
            original[name] = load(path)
            if value is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write(path, value)
    except BaseException:
        for name, value in reversed(original.items()):
            path = safe(root, name)
            if value is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write(path, value)
        raise


def manage(
    host,
    home=None,
    *,
    workspace=".dream-mem",
    scope="main",
    agent="main",
    channel_key=None,
    mode="skills",
    replace=False,
    remove=False,
):
    root = profile(host, home)
    if remove and not root.exists():
        raise ValueError("No such profile")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (
        host == "openclaw"
        and not home
        and os.getenv("OPENCLAW_CONFIG_PATH")
        and Path(os.environ["OPENCLAW_CONFIG_PATH"]).resolve() != root / "openclaw.json"
    ):
        raise ValueError("Use --home with a profile containing openclaw.json")
    state = f".dream-mem-{host}/install.json"
    receipt = safe(root, state)
    receipt.parent.mkdir(mode=0o700, exist_ok=True)
    with FileLock(str(safe(root, state + ".lock"))):
        previous = json.loads(load(receipt) or "{}")
        for name, expected in previous.get("hashes", {}).items():
            if digest(load(safe(root, name)) or "") != expected:
                raise ValueError(
                    f"{name} changed since installation. Reconcile it with the profile backup at {receipt} first."
                )
        if remove:
            if not previous:
                raise ValueError("No managed installation found")
            apply(root, {**previous["original"], state: None})
            return {"disconnected": host, "home": str(root)}
        if mode not in ("retrieval", "dream", "skills", "native"):
            raise ValueError("Unknown mode")
        if host == "openclaw" and scope != "main" and not channel_key:
            raise ValueError(
                "A group requires --channel-key matching the trusted OpenClaw session key"
            )
        if host == "openclaw" and scope == "main" and channel_key:
            raise ValueError("Use a group scope for a channel")
        client = DreamMem(workspace, bound_scope=scope)
        command = [
            sys.executable,
            "-I",
            "-c",
            "import sys;sys.path.insert(0,sys.argv.pop(1));from dream_mem.bridge import main;main()",
            str(SOURCE.resolve().parents[1]),
            "--workspace",
            str(client.workspace),
            "--scope",
            scope,
            "--host",
            host,
            "--mode",
            mode,
        ]
        config = {
            "home": str(root),
            "agent": agent,
            "scope": scope,
            "channelKey": channel_key,
            "command": command,
            "workspace": str(client.workspace),
            "mode": mode,
        }
        changes = render(host, config, replace)
        original = {name: load(safe(root, name)) for name in changes}
        if not previous and not replace:
            for name, content in original.items():
                if content is not None and name not in ("config.yaml", "openclaw.json"):
                    raise ValueError(f"{name} already exists. Review before using --replace.")
        record = {
            "hashes": {k: digest(v) for k, v in changes.items()},
            "original": previous.get("original", original),
        }
        apply(root, {**changes, state: dumps(record)})
        return {
            "connected": host,
            "home": str(root),
            "files": list(changes),
            "scope": scope,
            "workspace": str(client.workspace),
            "mode": mode,
            "next": "from dream_memory import Memory"
            if host == "tinyagent"
            else "Restart the host.",
        }
