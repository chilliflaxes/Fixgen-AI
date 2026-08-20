"""API tests: the contract the frontend depends on, and the auth boundary."""
from __future__ import annotations


def test_health_needs_no_token():
    """Everything else is locked, but a load balancer cannot log in."""
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        assert c.get("/health").status_code == 200


def test_queue_rejects_an_anonymous_caller(client):
    assert client.get("/api/bugs").status_code in (401, 403)


def test_queue_rejects_a_forged_token(client):
    resp = client.get("/api/bugs", headers={"Authorization": "Bearer not.a.real.token"})
    assert resp.status_code == 401


def test_register_then_use_the_returned_token(client):
    resp = client.post(
        "/api/auth/register",
        json={"email": "newbie@fixgen.ai", "password": "LongEnough@1", "full_name": "Newbie"},
    )
    assert resp.status_code in (200, 201), resp.text
    token = resp.json()["access_token"]
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "newbie@fixgen.ai"


def test_register_rejects_a_short_password(client):
    resp = client.post("/api/auth/register", json={"email": "weak@fixgen.ai", "password": "short"})
    assert resp.status_code == 422


def test_login_with_a_wrong_password_says_nothing_useful(client, user):
    """The message must not reveal whether the account exists — that difference
    is how an attacker enumerates valid emails."""
    bad_pass = client.post(
        "/api/auth/login", json={"email": user.email, "password": "WrongPass@2026"}
    )
    no_account = client.post(
        "/api/auth/login", json={"email": "ghost@fixgen.ai", "password": "WrongPass@2026"}
    )
    assert bad_pass.status_code == no_account.status_code == 401
    assert bad_pass.json()["detail"] == no_account.json()["detail"]


def test_queue_pagination_and_shape(client, auth, project, seeded_bugs):
    resp = client.get("/api/bugs", params={"limit": 2}, headers=auth)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] >= len(body["items"])
    assert len(body["items"]) <= 2
    assert {"id", "title", "status", "reported_at"} <= set(body["items"][0])


def test_unknown_bug_returns_404_not_500(client, auth):
    assert client.get("/api/bugs/999999", headers=auth).status_code == 404


def test_filing_a_bug_runs_the_pipeline_and_returns_every_stage(
    client, auth, project, fix_corpus
):
    resp = client.post(
        "/api/bugs",
        headers=auth,
        json={
            "project_id": project.id,
            "title": "mean() crashes on an empty series during the nightly rollup",
            "description": "The summary job dies when the filter matches no rows.",
            "stack_trace": (
                "Traceback (most recent call last):\n"
                '  File "calcx/stats.py", line 14, in mean\n'
                "    return total / len(values)\n"
                "ZeroDivisionError: division by zero"
            ),
        },
    )
    assert resp.status_code in (200, 201), resp.text
    result = resp.json()
    assert result["severity"] is not None
    assert result["component"] is not None
    assert result["elapsed_ms"] > 0
    assert {"layer1", "layer2", "layer3", "layer4"} <= set(result["stages"])
    # The trace names stats.py, so it had better be among the suspects.
    assert any("stats" in path for path in result["suspect_files"])


def test_feedback_updates_the_posterior_and_reports_it(client, auth, project, fix_corpus):
    filed = client.post(
        "/api/bugs",
        headers=auth,
        json={
            "project_id": project.id,
            "title": "Cache lookup raises instead of returning the default value",
            "description": "Reading a key that was never written blows up the request.",
        },
    ).json()
    bug_id = filed["bug_id"]

    resp = client.post(
        "/api/feedback",
        headers=auth,
        json={"bug_id": bug_id, "target_type": "severity", "action": "edit", "corrected_value": "Blocker"},
    )
    assert resp.status_code in (200, 201), resp.text
    body = resp.json()
    assert body["prior_before"] is not None
    assert body["prior_after"]["alpha"] != body["prior_before"]["alpha"] or \
        body["prior_after"]["beta"] != body["prior_before"]["beta"]


def test_feedback_on_an_untriaged_bug_says_so_instead_of_pretending(client, auth, seeded_bugs):
    resp = client.post(
        "/api/feedback",
        headers=auth,
        json={"bug_id": seeded_bugs[0], "target_type": "severity", "action": "accept"},
    )
    assert resp.status_code == 200
    assert "not been triaged" in resp.json()["message"]


def test_feedback_rejects_an_unknown_target_type(client, auth, seeded_bugs):
    resp = client.post(
        "/api/feedback",
        headers=auth,
        json={"bug_id": seeded_bugs[0], "target_type": "vibes", "action": "accept"},
    )
    assert resp.status_code == 422


def test_metrics_stats_shape(client, auth, seeded_bugs):
    body = client.get("/api/metrics/stats", headers=auth).json()
    assert body["bugs_total"] >= len(seeded_bugs)
    assert isinstance(body["severity_breakdown"], dict)


def test_system_panel_names_the_backends_actually_in_use(client, auth):
    """The viva question 'is this really running a transformer?' is answered by
    this endpoint, so it must always report the truth rather than an intention."""
    body = client.get("/api/metrics/system", headers=auth).json()
    assert body["text_encoder"]
    assert "llm_provider" in body
    assert isinstance(body["patch_validation"], bool)
