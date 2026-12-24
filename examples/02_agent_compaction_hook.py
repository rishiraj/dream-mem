"""A small observe/act loop with a real local tool, branching and budget control."""

from tempfile import TemporaryDirectory

from dream_mem import DreamMem
from dream_mem.config import WorkspaceConfig


def run(mem: DreamMem):
    tree = mem.session("release")
    tree.append("user", "I prefer short diffs. Always use pytest for releases.")
    pivot = tree.append("assistant", "I'll inspect the project instructions.")
    rejected = tree.append("assistant", "Review the build script first.")
    tree.rewind(pivot.id)
    tree.append("assistant", "Review the release checklist first.", parent_id=pivot.id)
    assert rejected not in tree.lineage()

    for query in ("release", "instructions", "testing", "review", "queue", "CI"):
        tree.append(
            "assistant",
            f"Look up {query}",
            tool_calls=[{"name": "search", "args": {"query": query}}],
        )
        hits = mem.search(query, top_k=2)
        tree.append("tool", "\n".join(hit.content for hit in hits) or "No hits.")
        # Before the next model invocation, replace its input with result["messages"].
        result = mem.compact("release")
        if result["compacted"]:
            assert result["tokens_freed"] > 0
            assert result["messages"][-1]["content"] == tree.lineage()[-1].content
            assert any("short diffs" in item["content"] for item in result["flushed_items"])
            print("Saved facts", result["flushed_items"])
            print("Branch tokens", result["tokens_before"], "→", result["tokens_after"])
            break
    else:
        raise AssertionError("The demo should cross its compaction threshold")
    print("Background review", mem.complete_session("release").result())


with TemporaryDirectory() as workspace:
    config = WorkspaceConfig(window_limit=240, flush_threshold=148, keep_recent_tokens=45)
    agent = DreamMem(workspace, config)
    agent.write("Release checklist requires a passing test suite.", target="memory")
    run(agent)
