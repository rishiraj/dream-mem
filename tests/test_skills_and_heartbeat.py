import yaml

from dream_mem.models import tokens
from dream_mem.seed import seed


def test_lazy_review(client):
    seed(client)
    item = client.skill_list()[0]
    assert set(item) == {"name", "description", "triggers"}
    assert tokens(yaml.safe_dump(item)) < 50
    assert tokens(client.skill_view(item["name"])) > 400
    assert "fixture size" not in client.boot_context()["context"]
    review = client.complete_session("release-review").result(timeout=3)
    assert review["created"] and review["tool_calls"] == 12
    body = client.skill_view(review["name"])
    assert yaml.safe_load(body.split("---")[1])["name"] == review["name"]
    assert "12. Run" in body
    assert not client.skill_distill_trace("release-review")["updated"]
    assert not client.skill_distill_trace("missing")["created"]


def test_heartbeat(client):
    quiet = client.heartbeat_check([{"title": "Routine newsletters"}, {"title": "CI passes"}])
    assert quiet["decision"] == "NO_REPLY" and quiet["summary"] == ""
    alert = client.heartbeat_check([{"title": "Failing prod alerts"}])
    assert alert["decision"] == "ALERT" and alert["urgency"] > 0.7 and alert["matched_rule"]
    client.write("Skip urgent emails", target="user")
    assert client.heartbeat_check([{"title": "Urgent email"}])["decision"] == "NO_REPLY"
    assert len(client.store().guard.heartbeat()) == 3


def test_quiet_pass_rule_does_not_mask_failing_checks(client):
    result = client.heartbeat_check([{"title": "CI failing prod alerts"}])
    assert result["decision"] == "ALERT"
