import pytest

from dream_mem import DreamMem, Scope


@pytest.mark.parametrize("group", ["group:team-alpha", "group:team-beta"])
def test_isolation(client, group, tmp_path):
    other = "group:team-beta" if group.endswith("alpha") else "group:team-alpha"
    client.write("Team uses the lunar index.", group)
    first = client.search("lunar index", group, at=None)
    for t in ("user", "daily", "memory"):
        client.write("lunar SECRET777 value", target=t)
    client.write("SECRET888 other lunar channel", other)
    client.session("common").append("user", "My password is SECRET777")
    tree = client.session("common", group)
    tree.append("user", "I prefer focused changes", token_count=250)
    tree.append("assistant", "OK", token_count=80)
    pinned = DreamMem(tmp_path, bound_scope=group)
    second = pinned.search("lunar index", group)
    assert [(x.id, x.bm25_score, x.vec_score) for x in first] == [
        (x.id, x.bm25_score, x.vec_score) for x in second
    ]
    output = [
        second,
        pinned.boot_context(group),
        pinned.compact("common", group),
        pinned.dream(group),
        pinned.history(group),
    ]
    assert "SECRET" not in str(output)
    assert "USER.md" not in str(output)
    assert all(h.scope == group for h in second)
    assert "focused changes" in (tmp_path / "groups" / group[6:] / "MEMORY.md").read_text()
    for method in (
        lambda: pinned.write("x", group, "user"),
        lambda: pinned.search("SECRET"),
        lambda: pinned.skill_list(),
        lambda: pinned.heartbeat_check([], group),
        lambda: pinned.boot_context(other),
    ):
        with pytest.raises(PermissionError):
            method()


@pytest.mark.parametrize(
    "name",
    [
        "group:../../main",
        "group:",
        "team",
        "group:alpha/beta",
        "group:..",
        "group:a\\..",
        "group:A",
    ],
)
def test_invalid(name):
    with pytest.raises(ValueError):
        Scope(name)


def test_no_personal_file_reads(client, tmp_path, monkeypatch):
    from pathlib import Path

    original = Path.read_bytes

    def check(path):
        if path.parent == tmp_path and path.name in ("USER.md", "MEMORY.md", "HEARTBEAT.md"):
            pytest.fail("Read personal file")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", check)
    client.write("We use Flux", "group:safe")
    client.search("Flux", "group:safe")
    client.dream("group:safe")
    client.boot_context("group:safe")


def test_links_and_path_traversal(client, tmp_path):
    group = client.store("group:eng")
    group.scaffold()
    path = tmp_path / "groups/eng/MEMORY.md"
    path.unlink()
    path.symlink_to(tmp_path / "USER.md")
    with pytest.raises(ValueError):
        client.search("x", "group:eng")
    path.unlink()
    path.hardlink_to(tmp_path / "USER.md")
    with pytest.raises(ValueError):
        client.dream("group:eng")
    with pytest.raises(ValueError):
        group.read("../../USER.md")
    with pytest.raises(ValueError):
        client.session("../other")
    with pytest.raises(PermissionError):
        group.commit({"AGENTS.md": "test"}, human=True)
