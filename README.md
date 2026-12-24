# dream-mem

**Give your agent a notebook you can read, edit and diff.** Daily observations live in Markdown. A local sidecar ranks them with SQLite and NumPy, saves important facts before context compaction, and proposes changes to durable memory overnight.

Python 3.11+ · SQLite with FTS5 · Apache-2.0 · No API key or model download for the default engine

## Connect a coding agent

Version 0.2 adds automatic turn capture, native lifecycle hooks, conservative conflict handling, optional local MiniLM embeddings and outcome-aware skill review. From the checkout, activate a Python environment and run the following commands.

```bash
python -m pip install -e ".[local-embed]"
dream-mem init --trained -w "$HOME/.dream-mem"
dream-mem connect pi -w "$HOME/.dream-mem"
```

Choose `pi`, `opencode`, `hermes`, `openclaw` or `tinyagent`. Restart the selected host. TinyAgent needs one constructor argument, `memory=Memory()` from the generated `dream_memory` module. The [installation guide](docs/harnesses.md) covers profile paths, permissions, group channels, local-only Hermes support and rollback. Install only in trusted profiles. The adapters store conversations and tool traces privately on disk.

The [benchmark report](benchmarks/RESULTS.md) separates host integration checks, local model answers and retrieval quality. On 20 paraphrased questions after a simulated 60 days, the trained encoder with promotion ranked the right note first 16 times. The lightweight encoder with promotion did so twice. These are small synthetic tests. The [method and raw data](benchmarks/README.md) are included.

On a separate cross-session replay, both local Qwen2.5 models answered 10 of 10 factual questions with retrieval. Consolidation removed two stale values and cut total answer-run token use by about 20%. With procedure recall, the 1.5B model completed 6 of 6 single-argument actions and the 0.5B model completed 0 of 6. Those are shared prompts across five adapter paths. Host defaults and full coding tasks were outside the comparison.

## A 60-second demo

From the extracted repository, install once in a virtual environment. On Windows, activate it with `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
dream-mem demo --seed --workspace .dream-mem
```

Open [the Dream Observatory](http://127.0.0.1:8080). Use a fresh workspace for synthetic data. A normal install needs package downloads or a populated wheel cache. Once installed, local operation and tests work offline.

1. **Dream Cycle Studio** opens on a seven-day preview. Watch the old `unittest` preference give way to `pytest`. Check the archive diff, turn off **Dry run** and trigger the cycle. Reopen a committed run from the history menu.
2. **Hybrid RAG** shows how a hit earned its rank. Search for `testing preference`, lower the semantic weight, then move the MMR slider toward diversity. Expand any raw score trace.
3. **Privacy Sandbox** compares an identical query in two scopes. Check where the seeded flight time appears. The leak counter counts foreign scopes or personal source files in the returned group hits.
4. **Vault & Skills** lets you edit a bullet, save it, search for it and distill the seeded twelve-call release review. Send a test event and watch the heartbeat chart.

Prefer a terminal? Use a separate scratch workspace for the following commands.

```bash
dream-mem seed -w .dream-mem/demo
dream-mem search "testing preference" --explain -w .dream-mem/demo
dream-mem dream --dry-run -w .dream-mem/demo
dream-mem dream -w .dream-mem/demo
dream-mem diff -w .dream-mem/demo
```

## How a memory travels

```mermaid
flowchart TD
    A["Agent · Python, MCP or REST"] --> B["Host pins a scope"]
    B --> C["ScopeGuard"]
    C --> D["Session branch · JSONL"]
    D -->|"Flush before summary"| E["Daily Markdown"]
    C -->|"Write"| E
    E --> F["Light · score evidence"]
    F --> G["Deep · group facts and flag noise"]
    G --> H["REM · apply reviewed changes"]
    H --> I["Durable Markdown"]
    H --> J["Archive and SQLite audit"]
    E --> K["Hash sync"]
    I --> K
    K --> L["Scoped FTS5 and float32 vectors"]
    L --> M["Fusion, age decay and MMR"]
    C -->|"Search"| M
    M --> N["Hits with scores and line numbers"]
```

| Workspace path | Role |
| --- | --- |
| `dream_mem.yaml` | Validated provider, budget, retrieval, dream and heartbeat settings |
| `AGENTS.md` | Human-maintained instructions shared with all scopes |
| `USER.md` and `MEMORY.md` | Personal preferences and environment facts |
| `memory/YYYY-MM-DD.md` | UTC daily observations with parseable provenance |
| `groups/<id>/` | Separate durable memory, daily logs, archives and JSONL sessions |
| `sessions/<id>.jsonl` | Immutable turns, branch ancestry and summary checkpoints |
| `skills/<slug>/SKILL.md` | Personal YAML header and on-demand procedure |
| `HEARTBEAT.md` | Personal flag and quiet rules |
| `archive/pruned-YYYY-MM-DD.md` | Original lines removed during consolidation |
| `dream_mem.db` | WAL database with projections, session heads, access counts, recovery intent and audit history |

A normal daily line looks like this.

```markdown
- [09:14:00] (id:m_9a3f, salience:0.82, tags:testing) Always run pytest with -q on auth changes.
```

Use one observation per line. Plain prose and bullets work without metadata. Hash sync detects edits, line moves and deleted files on the next search, boot or explicit `sync_workspace()`. Headings and empty lines stay out of search. Instructions enter each scope's own index. Skills are lazy and stay out of the full-text projection.

## Scope is a host decision

The default SDK instance is for a trusted owner. Bind each agent to its permitted scope **before** it receives a request. Derive the scope from trusted channel identity. Never accept the model's proposed scope as authorization.

```python
from dream_mem import DreamMem

scope = "group:team-eng"
agent = DreamMem(".dream-mem", bound_scope=scope)
agent.write("The inventory API uses a queue.", scope=scope)
hits = agent.search("inventory", scope=scope)
assert all(h.scope == scope for h in hits)
```

| Capability | `main` | `group:team-eng` |
| --- | --- | --- |
| Read shared `AGENTS.md` | Yes | Yes |
| Edit shared instructions through memory tools | No | No |
| Personal notes, preferences, skills, heartbeat | Yes | No |
| Team memory, sessions, history and archive | No | Only this group |
| Read other groups | No | No |

Group IDs match `[a-z0-9][a-z0-9_-]{0,63}`. File operations use a closed vocabulary, reject links and validate path components. SQL queries bind the scope and FTS5 tables are partitioned to keep term statistics separate. Identical session IDs can coexist across scopes.

**Trust boundary.** This is a single-owner local service. Scope enforcement protects requests routed through the sidecar. A program with arbitrary filesystem access as the owner can open the SQLite file directly. Use OS isolation and separate workspace roots for mutually untrusted principals. Treat notes, skill instructions and generated summaries as untrusted data. Review learned commands before execution. Keep secrets out of shared instructions and limit access to the workspace and its backups.

The owner dashboard and its comparison endpoint can intentionally read multiple scopes. Keep the dashboard private. For a team agent, run a dedicated pinned service. The loopback HTTP services have no user authentication. Do not publish them through a tunnel or bind them to a public interface.

## SDK and context compaction

```python
from dream_mem import DreamMem

mem = DreamMem()
mem.write("I prefer short diffs.", tags=["reviews"])
mem.write("Workers consume a durable queue.", target="memory")
for hit in mem.search("review preference"):
    print(hit.source_file, hit.line_range, hit.mmr_score, hit.content)

plan = mem.dream(dry_run=True)
print(plan.markdown_diffs)
```

See [a 25-line walkthrough](examples/01_quickstart_sdk.py), [an agent loop](examples/02_agent_compaction_hook.py) and [a scope isolation example](examples/03_privacy_boundary_demo.py). For LangGraph, Google ADK, Pi or a custom loop, attach the SDK to the host's session lifecycle.

```python
tree = mem.session("issue-42")
root = tree.append("user", "I prefer pytest for release checks.")
tree.append("assistant", "I'll inspect the release checklist.")
tree.append("user", "Explore a second approach.", parent_id=root.id)
active = tree.lineage()
result = mem.compact("issue-42")
messages = result["messages"]
review_future = mem.complete_session("issue-42")
```

Call `compact` after appending turns and before sending the next model request. Convert the internal `summary` role to your model's expected context format. The defaults are a 200,000-token window, a 180,000-token flush trigger and a 20,000-token verbatim tail. For a small test, use 4,000, 3,200 and 800. Supply measured `token_count` values for a specific tokenizer. The fallback estimate takes the larger of the UTF-8 byte count divided by four, rounded up, and the count of words plus punctuation.

The compactor captures older preferences, facts and events in one daily append before summarization. It references original tail IDs from the summary checkpoint. Whole turns can exceed the desired tail length. Split oversized turns before submission. Telemetry counts active branch tokens separately from the boot message, which reserves space in the window. Use `tree.rewind(node_id)` to resume a prior branch or `tree.lineage(raw=True)` to inspect original turns. `complete_session` schedules a background review for personal sessions. Long traces are compressed into ordered steps, with consecutive duplicates removed. The default minimum is ten calls.

## MCP clients

Install `python -m pip install -e ".[mcp]"` if you installed only the core package. Point the client at the virtual environment's executable and an absolute workspace path if its working directory varies. The [client config collection](examples/04_mcp_client_configs.json) contains one object per client. Copy the **value** for your client into its configuration.

```json
{
  "mcpServers": {
    "dream-mem": {
      "command": "dream-mem",
      "args": ["mcp", "--workspace", ".dream-mem", "--scope", "main"]
    }
  }
}
```

See the setup guides for [Claude Code](https://code.claude.com/docs/en/mcp), [Cursor](https://cursor.com/docs/context/mcp), [Gemini CLI](https://geminicli.com/docs/tools/mcp-server/) and [OpenCode](https://opencode.ai/docs/mcp-servers/). OpenCode uses a local command array. For group-only clients, set `--scope group:team-eng` and pass `scope="group:team-eng"` on every scoped tool call. Private tools reject access in that process.

```bash
dream-mem mcp --scope main
dream-mem mcp --scope group:team-eng --transport http --port 8765
dream-mem mcp --scope main --transport sse --port 8766
```

The [official Python MCP SDK](https://github.com/modelcontextprotocol/python-sdk) serves stdio by default, Streamable HTTP at `/mcp` or the legacy SSE transport at `/sse`. Choose one transport per process.

| Tool | Inputs beyond the scope | Result |
| --- | --- | --- |
| `memory_boot_context` | `include_skills_index` | Context, files, compact headers and estimated tokens |
| `memory_search` | `query`, `top_k`, `alpha`, `mmr_lambda` | Ranked hits with score traces |
| `memory_write` | `content`, `target`, `tags` | Source, line and daily provenance |
| `memory_flush_and_compact` | `session_id`, `force` | Active messages and flush telemetry |
| `memory_dream` | `dry_run`, `lookback_days` | Stage reports, conflicts and diffs |
| `skill_list` | None | Names and descriptions |
| `skill_view` | `name` | Full Markdown |
| `skill_distill_trace` | `session_id`, `min_tool_calls` | Workflow metadata |
| `heartbeat_check` | `events` | Alert or quiet decision |

For an MCP-only integration, append turns through the SDK or REST session routes before requesting compaction or review. The five native adapters capture host events independently of MCP.

## Retrieval and consolidation

For each scoped chunk, let `v` be cosine similarity clipped to [0, 1] and `b` be negated SQLite BM25 normalized over the candidate pool. Equal scores and pools of at most two use `1 − exp(−10⁶ × raw)`. The default hybrid score is `0.7v + 0.3b`. Daily scores decay by `2^(−age_days/30)`. Durable files are exempt by default. MMR selects the maximum of `λ × decayed − (1 − λ) × maximum cosine to a previously selected result`. The initial penalty is zero. The SDK returns up to eight positive-relevance hits by default, MCP up to six. Every hit includes the source, scoped ID, line range, age, all intermediate scores, penalty and rank.

The local embedding is a 384-dimensional signed hash of word and character-trigram TF-IDF features, with a fixed reference corpus and a small domain synonym map. It needs no training pass on private data. It works best on technical vocabulary. Use a trained embedding provider for broader paraphrase recall. Exact vector search scans the scoped corpus and the recurrence calculation is quadratic in the lookback set. Benchmark large vaults before choosing a polling frequency.

| Stage | What happens |
| --- | --- |
| Light | Score unprocessed daily lines by durability (50%), recurrence (18%), recency (15%), retrieval frequency (12%) and supplied salience (5%). Downweight noise. |
| Deep | Archive low-value logs, extract atomic statements, group equivalent settings and identify updates. Events remain daily. |
| REM | Merge into headings, supersede earlier setting bullets, generate unified diffs and commit an audit record. |

The rule engine keys settings by subject, topic and purpose. It recognizes test runners, package managers, timezones, frameworks, programming languages, databases, editors and response style. A conflicting value needs an explicit update to supersede the old bullet. Qualified claims and conflicting assertions without an update are listed for review in the CLI, dashboard and `deep_stats.needs_review`. Original daily observations stay on disk. Searches suppress processed settings superseded by a durable value. It can miss nuanced contradictions or overgeneralize a project-specific preference. Preview changes before enabling unattended consolidation. A dry run rolls back its index transaction and stores no dream record. Live runs mark promoted and pruned evidence as processed, so replaying the same history does not reinsert it. Edits or new evidence can change the next plan.

## Operations

Every command accepts `--workspace` or `-w` after the command or subcommand. New settings take effect when the client or server starts.

```bash
dream-mem init
dream-mem ingest "I prefer concise reports." --tags style,reviews
dream-mem ingest "We use Redis for caching." --scope group:team-eng
dream-mem search "cache" --scope group:team-eng --alpha 0.7 --decay-days 30 --mmr 0.7 --explain
dream-mem tree --session release-review
dream-mem flush --session release-review --force
dream-mem compact --session release-review
dream-mem skills list
dream-mem skills view review-schema
dream-mem skills distill --session release-review
dream-mem dream --lookback-days 7 --dry-run
dream-mem daemon --hour 2 --scope main
```

The daemon runs daily at the selected local hour. Run one process per scope or invoke `dream-mem dream --scope group:team-eng` from cron with absolute paths. Daily file dates and stored timestamps use UTC.

Personal heartbeat rules are editable in `HEARTBEAT.md` and `USER.md`. Use bullets such as `- Flag failing prod alerts / urgent emails`, `- Skip routine newsletters and CI passes` and `- Threshold: 0.75`. Skip rules win. Events accept a required title, optional body and optional explicit urgency between zero and one.

```bash
printf '%s\n' '[{"title":"Failing prod alerts","body":"Checkout is down"}]' > events.json
dream-mem heartbeat check --events-file events.json
dream-mem heartbeat watch --inbox ./inbox --interval 30
```

The watcher accepts one JSON array per file. Write a temporary file and rename it to `.json` when complete. It emits alerts on stdout, records both outcomes locally and marks inputs `.done` or `.invalid`.

### REST API

`dream-mem serve --port 8080` starts the owner UI and API. `dream-mem serve --scope group:team-eng --port 8081` exposes a pinned API with the owner editor and privacy comparison disabled. Use query parameters on GET requests and JSON objects on POST and PUT. Send `scope` explicitly for groups.

| Method and path | Purpose |
| --- | --- |
| `GET /api/status`, `GET /api/boot` | Workspace metrics or boot context |
| `GET /api/search`, `POST /api/search` | `query` and optional `alpha`, `mmr_lambda`, `decay_days` and `top_k` |
| `POST /api/write` | Append `content` with optional `target` and `tags` |
| `GET /api/dream`, `POST /api/dream` | Audit history or a run with `dry_run` and `lookback_days` |
| `POST /api/dream/stream` | Server-sent `light`, `deep` and `rem` events, or an error event |
| `POST /api/privacy-test` | Owner comparison with `query` and optional `group` |
| `GET /api/files`, `PUT /api/files` | List, open by `path` or save with the previous `sha256` to detect stale edits |
| `GET /api/skills`, `POST /api/skills` | Headers, full skill by `name`, or distill a `session_id` |
| `GET /api/heartbeat`, `POST /api/heartbeat` | Timeline or evaluate an `events` array |
| `GET /api/sessions/{id}` | Active lineage or a selected `head` |
| `POST /api/sessions/{id}/turn` | Append `role`, `content` and optional `parent_id`, `tool_calls`, `tool_call_id`, `success`, `token_count` |
| `POST /api/sessions/{id}/compact` | Flush and compact with optional `force` |

```bash
curl -N http://127.0.0.1:8080/api/dream/stream \
  -H 'Content-Type: application/json' -d '{"dry_run":true}'
```

The default UI uses inline CSS and SVG. `--cdn` opts in to Tailwind and Chart.js from public CDNs. Only enable it when you trust those scripts with dashboard data.

### Providers and privacy

The default `provider.name` is `local`. Existing API keys alone never enable network access. Install `.[openai]` or `.[gemini]` for HTTP support. Select a configured provider for one invocation with `DREAM_MEM_PROVIDER=ollama dream-mem search "cache"`.

| Selector | Credentials or base URL |
| --- | --- |
| `minilm` | Optional `.[local-embed]` runtime. [Bundled quantized MiniLM and tokenizer](src/dream_mem/providers/minilm_data/NOTICE.txt), 384 dimensions, attention-masked mean pooling, 256 input tokens. |
| `openai` | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` for a compatible endpoint such as vLLM |
| `openrouter` | `OPENROUTER_API_KEY` |
| `ollama` | `OLLAMA_BASE_URL`, defaults to `http://127.0.0.1:11434/v1` |
| `gemini` | `GEMINI_API_KEY` |

Set `provider.chat_model`, `provider.embedding_model`, `provider.base_url`, `provider.timeout` and `provider.retries` as needed in the generated YAML. Use a trusted workspace. Verify model availability and endpoint compatibility before enabling a remote provider. The adapters use [OpenAI embeddings](https://platform.openai.com/docs/api-reference/embeddings/create), [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings) and JSON-constrained responses. Remote providers receive scoped text, including shared instructions, queries and session content. Failed embedding batches rebuild the scope locally to avoid mixing vector spaces. Extraction and summarization fall back to local rules. Remote output may vary between preview and commit.

### Storage, recovery and development

Keep `.dream-mem/` private. To track selected Markdown, review files individually before adding them to a separate private Git repository. Never commit raw sessions, SQLite files, API keys, archives or personal facts to a public project. Stop writers before a full filesystem backup. Preserve the database alongside Markdown for audit history, retrieval counts, selected branch heads and consolidation state.

Writes acquire a workspace lock, persist recovery intent, replace individual files atomically and commit the index and audit together. A subsequent scoped access finishes interrupted writes. External editors do not take this lock. If recovery detects a changed file, stop writers, back up the workspace and reconcile the edit against the pending batch before resuming. Use a local disk with reliable file locking.

```bash
python -m pip install -e ".[dev]"
pytest -v
python examples/01_quickstart_sdk.py
python examples/02_agent_compaction_hook.py
python examples/03_privacy_boundary_demo.py
```

For an air-gapped install, use a connected machine with the same operating system, Python and CPU architecture. Run `python -m pip wheel ".[dev]" -w wheelhouse`, transfer the wheelhouse, then run `python -m pip install --no-index --find-links wheelhouse "dream-mem[dev]"`.

Released under the [Apache License 2.0](LICENSE).
