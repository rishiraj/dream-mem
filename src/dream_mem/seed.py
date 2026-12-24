"""Repeatable synthetic demo data, relative to the current UTC date."""

from datetime import timedelta

from .models import now
from .skills import skill_path
from .storage.markdown_store import atomic_write


def seed(client):
    stamp = now().replace(microsecond=0)
    with client.db.lock:
        store = client.store()
        tree = client.session("release-review")
        if tree.nodes():
            return {"seeded": False, "reason": "release-review session already exists"}
        client.write("I prefer unittest for the test runner.", target="user")
        client.write("My flight to Bengaluru departs at 18:45 on Friday.", target="user")
        client.write("Private staging uses hostname orchid.internal.", target="memory")
        for age in reversed(range(14)):
            store.append_many(
                [
                    f"CI check log: {1419 - age} passed",
                    "I prefer short diffs and concise review notes.",
                    "We switched to pytest everywhere.",
                    "The API uses a Redis cache for product lookups."
                    if age % 2
                    else "Architecture decision: workers consume jobs from a durable queue.",
                    [
                        "Review the onboarding notes tomorrow.",
                        "Design sync on Friday.",
                        "Flight at 18:45 tomorrow.",
                        "Thanks!",
                    ][age % 4],
                ],
                tags=["demo"],
                timestamp=stamp - timedelta(days=age),
            )
        team = client.store("group:team-eng")
        team.scaffold()
        team.append_many(
            [
                "Team decided to ship the inventory API behind a feature flag.",
                "Release meeting tomorrow.",
                "CI: 84 passed",
            ],
            tags=["release"],
        )
        team.write("The inventory service is owned by team-eng.", target="memory")
        guide = skill_path(store, "review-schema")
        if not guide.exists():
            checks = [
                "Verify the migration applies to an empty database",
                "Check existing rows against new constraints",
                "Measure lock duration on a disposable copy",
                "Compare the query plans for hot paths",
                "Inspect all writers for version compatibility",
                "Confirm indexes match access patterns",
                "Verify the rollback procedure",
                "Record any manual backfill steps",
            ]
            body = "---\nname: review-schema\ndescription: Review a database migration safely.\ntriggers: [migration, schema]\n---\n\n# Review a schema migration\n\n"
            for i, check in enumerate(checks, 1):
                body += f"{i}. {check}. Capture the command, fixture size and observed result in the review. If the evidence is missing, flag the check as unverified before scheduling a rollout.\n\n"
            atomic_write(guide, body)
        for i, (name, value) in enumerate(
            [
                ("inspect", "git status --short"),
                ("read", "pyproject.toml"),
                ("search", "release version"),
                ("read", "CHANGELOG.md"),
                ("inspect", "git diff --stat"),
                ("test", "pytest -q"),
                ("lint", "ruff check src"),
                ("build", "python -m build"),
                ("check", "python -m pip check"),
                ("inspect", "git diff --check"),
                ("read", "README.md"),
                ("report", "release notes"),
            ]
        ):
            tree.append(
                "assistant",
                f"Review step {i + 1}",
                tool_calls=[{"name": name, "arguments": {"target": value}, "success": True}],
            )
        for i in range(18):
            title = (
                "Failing prod alerts"
                if i in (3, 10, 15)
                else "Urgent email from on-call"
                if i == 7
                else "Routine newsletter"
                if i % 2
                else "CI passes"
            )
            client.heartbeat_check(
                [{"title": title}], at=stamp - timedelta(minutes=(18 - i) * 15)
            )
        return {"seeded": True, "days": 14, "trace": "release-review", "scope": "group:team-eng"}
