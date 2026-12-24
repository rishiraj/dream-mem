"""Write, retrieve, preview and consolidate in a disposable workspace."""

from tempfile import TemporaryDirectory

from dream_mem import DreamMem

with TemporaryDirectory() as workspace:
    mem = DreamMem(workspace)
    mem.write("I prefer unittest.", target="user")
    mem.write("I switched to pytest everywhere.", tags=["testing"])
    mem.write("The service uses a durable queue.")
    mem.write("CI check log: 1419 passed")

    for hit in mem.search("testing with pytest", top_k=3):
        print(hit.source_file, hit.line_range, round(hit.hybrid_score, 3), hit.content)

    preview = mem.dream(dry_run=True)
    print(preview.light_stats.counts)
    assert not mem.history()

    run = mem.dream()
    assert run.markdown_diffs == preview.markdown_diffs
    for delta in run.markdown_diffs.values():
        print(delta)
    assert "pytest" in mem.boot_context()["files"]["USER.md"]
