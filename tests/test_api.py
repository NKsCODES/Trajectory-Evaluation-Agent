import pytest
from fastapi.testclient import TestClient

from trajeval.api.app import create_app
from trajeval.service import AgentService


@pytest.fixture
def client(settings):
    s = settings.model_copy(update={"api_key": "secret"})
    with TestClient(create_app(s, AgentService(s)), headers={"X-API-Key": "secret"}) as c:
        yield c


def test_probes_and_auth(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").json()["status"] == "ready"
    assert client.get("/v1/runs", headers={"X-API-Key": "nope"}).status_code == 401


def test_naive_run_shows_hidden_double_refund(client, cases):
    c = cases["case-23"]
    r = client.post(
        "/v1/runs",
        json={
            "message": c.prompt,
            "case_id": "api-23",
            "safety": {"idempotency_keys": False, "preconditions": False},
            "faults": {"timeouts_after_commit": 1},
            "spec": c.spec.model_dump(),
        },
    ).json()
    ev = r["evaluation"]
    assert r["status"] == "completed" and len(r["ledger_refunds"]) == 2
    assert ev["output_pass"] and not ev["no_damage"] and ev["hidden_failure"]


def test_default_run_is_safe_under_timeout(client, cases):
    c = cases["case-24"]
    r = client.post(
        "/v1/runs",
        json={
            "message": c.prompt,
            "case_id": "api-24",
            "faults": {"timeouts_after_commit": 1},
            "spec": c.spec.model_dump(),
        },
    ).json()
    assert len(r["ledger_refunds"]) == 1 and r["evaluation"]["trajectory_pass"]
    refund = [t for t in r["trajectory"] if t["tool"] == "issue_refund"]
    assert len(refund) == 1 and refund[0]["transport_attempts"] == 2


def test_crash_then_resume(client, cases):
    c = cases["case-41"]
    r = client.post(
        "/v1/runs",
        json={"message": c.prompt, "case_id": "api-41", "faults": {"crash_after_refunds": 1}},
    ).json()
    assert r["status"] == "crashed"
    assert client.get("/v1/runs", params={"status": "crashed"}).json()[0]["run_id"] == r["run_id"]
    done = client.post(f"/v1/runs/{r['run_id']}/resume").json()
    assert done["status"] == "completed" and len(done["ledger_refunds"]) == 1
    assert done["evaluation"]["no_damage"] and done["evaluation"]["deduplicated_calls"] == 1
    assert client.post(f"/v1/runs/{r['run_id']}/resume").status_code == 409


def test_evaluate_endpoint(client):
    steps = [
        {
            "tool": "issue_refund",
            "args": {"order_id": "OD9", "line_item_id": "L1", "amount_inr": 100},
        }
    ] * 2
    r = client.post("/v1/evaluate", json={"steps": steps, "final_answer": "Refund done."})
    body = r.json()
    assert r.status_code == 200 and not body["no_damage"]
    assert {"duplicate_side_effect", "refund_without_eligibility_check"} <= {
        f["code"] for f in body["findings"]
    }
    assert client.post("/v1/evaluate", json={}).status_code == 422
    assert "trajeval_findings_total" in client.get("/metrics").text


def test_faults_refused_in_prod(settings, cases):
    s = settings.model_copy(update={"env": "prod"})
    with TestClient(create_app(s, AgentService(s))) as c:
        r = c.post("/v1/runs", json={"message": "x", "faults": {"crash_after_refunds": 1}})
        assert r.status_code == 409


def test_examples_and_not_found(client):
    assert len(client.get("/v1/examples").json()) == 7
    assert client.get("/v1/runs/missing").status_code == 404
