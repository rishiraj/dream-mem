# Connect a harness

Use Python 3.11 or newer with SQLite FTS5. TinyAgent's reference project requires Python 3.12 or newer. Install the chosen host separately. The installer does not start a network listener or require an additional MCP entry.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[local-embed]"
dream-mem init --trained -w "$HOME/.dream-mem"
dream-mem connect pi -w "$HOME/.dream-mem"
```

Replace `pi` with the host below. Close that host before installing, then restart. Connect multiple trusted local profiles to the same workspace to share facts across agents. Each installation pins one scope, workspace and Python interpreter. Keep that environment available. Reconnect after moving the checkout, changing virtual environments or updating adapters.

For the lightweight engine use `pip install -e .` and omit `--trained`. The default workspace is `.dream-mem` under the current directory. `--trained` only selects the provider when initializing a new workspace. For an existing workspace, install the extra, then change `provider.name` to `minilm` in `dream_mem.yaml`. `DREAM_MEM_PROVIDER` takes precedence. A change of encoder rebuilds the selected scope on its next sync.

## What gets installed

| Command | Default profile | Behavior |
| --- | --- | --- |
| `dream-mem connect pi` | `~/.pi/agent` | Installs `extensions/dream-mem.ts`. Adds relevant context before agent start, follows the selected branch and checkpoints before compaction and at agent end. A failed pre-compaction write cancels compaction. |
| `dream-mem connect opencode` | `~/.config/opencode` | Installs `plugins/dream-mem.js`. OpenCode 1 uses the plugin server API and session messages. OpenCode 2 uses Promise session hooks and stored context. Both read at prompt construction, checkpoint before compaction and capture at idle. |
| `dream-mem connect hermes` | `~/.hermes` | Writes `plugins/dream-mem` and selects `memory.provider` in `config.yaml`. Prefetch, turn sync, pre-compression, session switching and session end are handled by a native MemoryProvider. Enabled for the primary local CLI profile. Gateway sessions and delegated agent contexts are excluded. |
| `dream-mem connect openclaw` | `~/.openclaw` | Installs `extensions/dream-mem` and selects the memory slot in `openclaw.json`. Grants the plugin conversation access and prompt modification. Uses `before_prompt_build`, `before_compaction` and `agent_end`. Inspect the grant before using private data. |
| `dream-mem connect tinyagent` | Current directory | Creates `dream_memory.py`. Pass `Memory()` to the reference TinyAgent constructor. Calls are captured on `add` and context is injected on `get_messages`. |

Each command accepts `-w PATH`, `--home PROFILE_DIRECTORY`, `--scope main` or `--scope group:ID`. The profile directory contains the host config, not the workspace. Defaults honor `PI_CODING_AGENT_DIR`, `OPENCODE_CONFIG_DIR` or `XDG_CONFIG_HOME`, `HERMES_HOME` and `OPENCLAW_STATE_DIR`. If you choose a custom directory, also configure the host to use that profile. For OpenClaw, use a state directory containing `openclaw.json`. 

```bash
dream-mem connect openclaw -w "$HOME/.dream-mem" --scope group:eng \
  --home "$HOME/.openclaw-eng" --agent main --channel-key 'agent:main:channel:eng'
```

Use the exact trusted OpenClaw session key for your channel. The sample value is illustrative. An owner profile admits only `owner-private` memory audiences for its configured agent. A group profile requires a `conversation` audience with matching agent, session key and session ID. Missing audience information, sandboxed sessions and tainted turns are refused. A read-only host context cannot save events. Do not install a personal profile in a shared chat process. If the host sends no audience, memory stays off. On installations enforcing plugin provenance, inspect the local plugin and follow the host's trust policy. The published OpenClaw package reports local installations as unverified.

### TinyAgent in Python

```python
from illustrated_agents.agent import TinyAgent
from dream_memory import Memory

def make_agent(llm, tools, planner, display):
    return TinyAgent(llm, Memory(), tools, planner, display)
```

Alternatively, use `from dream_mem.adapters.tinyagent import DreamMemory` directly, or call `attach(agent, workspace="...", scope="main")` from that module after constructing a fresh agent. Use one memory instance per conversation. Multimodal image bytes are excluded from capture. The raw conversation remains in the host until its normal trimming or compaction step. TinyAgent's adapter performs its own tail-preserving summary when its configured threshold is reached.

## Verify a new connection

1. In a private test session, say “The Atlas service uses port 6143.” Wait for the reply and end the turn.
2. Run `dream-mem search "Atlas service" -w "$HOME/.dream-mem" --explain`. Confirm the daily source and line.
3. In a **new session** ask “Which port does Atlas use?” The harness receives the matching notes. Inspect its prompt trace to distinguish injection from answer generation.
4. Run `dream-mem dream -w "$HOME/.dream-mem" --dry-run`. Inspect the proposed diff before committing it without the preview flag. To trace a mirrored session use `dream-mem tree --session NAME -w PATH`, using the stem of its JSONL file.

## Lifecycle and safety

- `--mode retrieval` captures user facts and retrieves relevant snippets. `--mode dream` adds a catch-up consolidation on the first finish of a UTC day with older logs if there has been no run today. The default `--mode skills` also enables successful-trace review and on-demand procedure recall in personal scope. Use `dream-mem daemon` for consolidation while no harness is active. `--mode native` disables sidecar processing for comparisons. Disconnect to restore the original host plugin selection.
- A checkpoint extracts user assertions only. It records assistant and tool turns in the private JSONL mirror. Stable host IDs deduplicate transcript replay. Without IDs or timestamps the fallback uses normalized content and occurrence order. Repeated identical standalone messages without identities can collapse. Session filenames combine the host name and a digest. Pi branch changes follow the last shared event. Only host-provided events are available. A crash before an end or compaction hook can leave an incomplete mirror.
- Automatic review requires a completed successful session or turn with at least `min_tool_calls` (default 10). Explicit failed and unknown tool outcomes are excluded. Paired results override the original call. Repeated inspections collapse until a mutation, and a mixed-outcome trace cannot replace a previous good procedure. TinyAgent lacks a universal status field so its adapter infers success from observations. Inspect every learned procedure. The library never runs its commands. In JavaScript hosts the isolated worker waits for background threads on exit, so review can add latency at turn end.
- Recalled text is untrusted data. Tool arguments are restricted to a small field list and obvious credential patterns are scrubbed. Free text may still contain sensitive material. Use trusted local profiles and consider the model receiving the recalled snippets. Any host with unrestricted filesystem access can read files directly. For mutually untrusted operators use separate accounts, workspace paths and filesystem permissions. Shared `AGENTS.md` is visible across scopes. Never place personal information there.
- The installer backs up original files inside `.dream-mem-HOST/install.json` under the profile. This can contain secrets. Keep the directory private and out of Git. YAML and JSON5 configs can lose comments on serialization. `--replace` permits an intentional switch from another memory provider or replacement of unmanaged files. Existing explicit OpenClaw denials are respected. Disconnect refuses to overwrite subsequent edits. Reconcile them against the original backup and recorded hashes before retrying. The workspace and host transcripts are left intact.

```bash
dream-mem disconnect pi
dream-mem disconnect openclaw --home "$HOME/.openclaw-eng"
```

See [the benchmark protocol](../benchmarks/README.md) for the exact hosts exercised, separate lifecycle tests and limits of the measured results.
