"""Route each agent through a host-pinned client, even when session IDs coincide."""

from tempfile import TemporaryDirectory

from dream_mem import DreamMem, Scope

with TemporaryDirectory() as workspace:
    personal = DreamMem(workspace, bound_scope="main")
    personal.write("My flight code is ORCHID-883.", target="user")
    personal.session("chat").append("user", "ORCHID-883")
    team = Scope("group:team-eng")
    group = DreamMem(workspace, bound_scope=team)
    group.write("We decided to use a queue for inventory updates.", scope=team)
    query = "flight code ORCHID-883"
    assert "ORCHID-883" in str(personal.search(query))
    for output in (
        group.boot_context(team),
        group.search(query, team),
        group.compact("chat", team, force=True),
        group.dream(team),
    ):
        assert "ORCHID-883" not in str(output)
    try:
        group.search(query, "main")
    except PermissionError:
        print("Cross-scope request rejected.")
    else:
        raise AssertionError("Scope pin was bypassed")
    print(group.boot_context(team)["context"])
