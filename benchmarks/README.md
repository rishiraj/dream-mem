# Evaluation protocol

[Results](RESULTS.md) · [Host checks](results/native.json) · [Adapter replay and Qwen 0.5B answers](results/matrix.json) · [Qwen 1.5B answers](results/larger.json) · [Long-term retrieval](results/long_term.json)

## What the numbers mean

The central question is whether a future session can retrieve an earlier fact, avoid obsolete advice and use a successfully demonstrated tool procedure. These tests isolate those mechanisms. There are three distinct experiments.

1. **Native lifecycle.** `native.py` installs the adapters in temporary profiles. The real Pi and OpenCode CLIs send requests to a loopback recorder that acknowledges them with a fixed response. Assertions check the main request payload and subsequent storage. Hermes loads the provider through its plugin loader and exercises its real MemoryManager. TinyAgent runs twice with an instrumented response recorder. OpenClaw CLI inspection verifies the manifest and selected memory slot. The package’s HookRunner executes the three hooks using explicit caller contexts, including denial cases. The container refused the OpenClaw spawn broker's Unix socket with `EPERM`. An actual gateway, chat account and plugin provenance approval were not tested.
2. **Cross-session adapter replay.** `matrix.py` builds 20 fresh workspaces across five integrations and four modes. Pi, OpenClaw and OpenCode 1 use simulated event envelopes against their installed JavaScript callbacks. Hermes uses its Python MemoryManager and TinyAgent uses the generated Memory class. All sidecar IO, embedding, retrieval, pruning, review, compaction checkpoints and consolidation run locally. No capture or search output is supplied by the driver. Model inference uses a common prompt with only the returned context and a question. This controls for differences in host system prompts. It cannot measure native planning, default vendor memory or full agent performance.
3. **Long-term retrieval.** `long_term.py` writes 20 facts, optionally promotes them, adds 20 distractors timestamped 60 days later and runs 20 fixed paraphrases at that simulated time. Original daily entries decay by two half-lives. Durable entries remain pinned. Ranking uses the default hybrid configuration and MMR. Recall@k measures whether the intended statement appears among the first k items. MRR@8 averages reciprocal rank with a zero for a miss. Query timing includes file sync. Setup includes indexing and any cold model initialization.

### Four conditions

| Stored label | Intervention |
| --- | --- |
| `native` | New session with no sidecar and no prior conversation supplied to the answering model. This is a cold-start control. |
| `retrieval` | Checkpoints plus ranked daily snippets. |
| `dream` | Same capture with a live dream after each training session. |
| `skills` | Same dream sequence plus automatic review of tool outcomes and relevant procedure recall. |

Each enabled integration sees two sessions containing 14 assertions and two traces of 12 calls each. Each trace includes one failure and redundant successful inspections. The current backend runner and scripting language change. Frontend and networking settings must survive the updates. Questions are evaluated after leaving the training sessions. All prompts are synthetic. The small matrix uses the default lightweight encoder. The separate semantic benchmark measures MiniLM.

- **Evidence** is a case-insensitive target substring in injected context. A hit can coexist with stale evidence, which is counted separately on update questions.
- **Answer accuracy** uses exact case-insensitive match after stripping common surrounding punctuation. There are 10 factual questions, including two changed settings and two controls on neighboring entities. The question set and extractor were developed together. Early runs with the full skill document and with numbered steps produced no successful 0.5B workflow actions. The final adapter sends concise descriptions of relevant operations. Two questions about a second workflow were added after this change. This development set cannot establish generalization.
- **Actions** are six single-argument tasks. The evaluator passes a one-word model choice to an inert local fixture for that question's tool. The argument must select the correct fixture. Unknown or malformed replies abstain. Only invoked actions count as calls. The two fixed 12-call training traces are reported separately. These tasks do not predict success at arbitrary shell commands or multi-step coding.
- **Tokens** are llama.cpp prompt and generation usage over 16 answers per condition, including the common system prompt. They exclude training transcripts, host prompts and local embedding work. Identical serialized message lists share a generation within each model run. A request number maps each output to its cached source. Five adapters seeing the same evidence are correlated observations.
- **Privacy** checks for one personal and one group sentinel in the opposite scope over five queries per case. The enabled modes have two positive controls each. The no-sidecar control is excluded from the privacy total. See the separate automated isolation tests for additional cases.

## Reproduce

Install the repository with `python -m pip install -e ".[dev]"` using Python 3.12. The model-free test suite and long-term benchmark run offline after installation. The native probes additionally need the listed host packages and their dependencies. OpenCode may resolve its own plugin dependencies on first use. Keep all host packages outside this public repository.

| Component | Version used |
| --- | --- |
| Node.js | 24.24.0 |
| Pi | `@earendil-works/pi-coding-agent@1.11.0` |
| OpenCode | `opencode-linux-x64@1.19.6` and `@opencode/cli-linux-x64@2.6.7` |
| OpenClaw | `openclaw@2026.12.20`. The HookRunner probe is tied to that distribution's internal export. |
| Hermes | [NousResearch/hermes-agent at ccf7a54](https://github.com/NousResearch/hermes-agent/tree/ccf7a54a5d3160e92fe5323267afe8e1a9c9337e), memory modules from 1.0.6 |
| TinyAgent | [illustrated-agents 0.1.1](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents), commit prefix `2fbd07e593` |
| llama.cpp | b13687 CPU server with one slot, temperature 0, seed 42, max 10 completion tokens |

Run commands from the repository root. Point `HERMES_SRC` to the Hermes checkout and `TINY_SRC` to the reference project's `src` directory. Install their import-time dependencies first. The matrix needs the Hermes memory manager and Node, while `--input` can rescore an existing replay without importing any host package. The native command takes absolute paths to each binary and the OpenClaw package's `dist` directory.

```bash
python -m pytest -v
OPENBLAS_NUM_THREADS=1 python benchmarks/long_term.py
export PYTHONPATH="$HERMES_SRC:$TINY_SRC:$PYTHONPATH"
python benchmarks/native.py --pi "$PI_BIN" --opencode "$OC1_BIN" \
  --opencode-v2 "$OC2_BIN" --openclaw "$CLAW_BIN" --openclaw-dist "$CLAW_DIST"
python benchmarks/matrix.py --jobs 2 --out /tmp/replay.json
```

For answer scoring use a loopback llama.cpp server in a second terminal. The optional generation models are external evaluation inputs. The repository bundles only the quantized MiniLM encoder. Obtain the desired GGUF from the official model page, verify the digest and point `GGUF` to that file.

```bash
llama-server -m "$GGUF" --port 8290 -t 1 -tb 2 -c 4096 --parallel 1 --alias local --no-warmup
```

| Model file | SHA-256 |
| --- | --- |
| [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| [Qwen2.5-1.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |

```bash
python benchmarks/matrix.py --input /tmp/replay.json \
  --answer-url http://127.0.0.1:8290/v1 --out benchmarks/results/matrix.json
# Restart the server with the 1.5B file before the second command.
python benchmarks/matrix.py --input /tmp/replay.json \
  --answer-url http://127.0.0.1:8290/v1 --out benchmarks/results/larger.json
python benchmarks/report.py
```

Output files contain synthetic text and model replies. Avoid evaluating private conversations in a public checkout. Exact timing and generation can vary across CPU kernels. The date embedded in daily filenames changes with the UTC day.
