"""System tests: drive the whole platform through its HTTP API."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentguard.api.app import create_app
from agentguard.container import build_container
from agentguard.reliability.manager import RecoveryConfig
from agentguard.reliability.retry import RetryPolicy

FAST = RecoveryConfig(retry=RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter=0.0))


def wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while not predicate():
        if time.time() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.02)


@pytest.fixture
def client(container):
    with TestClient(create_app(container)) as c:
        yield c


def agent_body(name="sim", **overrides):
    body = {"name": name, "provider": "simulated", "model": "mock-strong", "role": "operator",
            "allowed_tools": ["calculator", "read_file", "send_email"]}
    return {**body, **overrides}


class TestAgentsAndTools:
    def test_health(self, client):
        assert client.get("/health").json()["status"] == "ok"

    def test_agent_lifecycle(self, client):
        assert client.post("/api/agents", json=agent_body()).status_code == 201
        listed = client.get("/api/agents").json()
        assert listed[0]["name"] == "sim" and listed[0]["loaded"] is True
        assert client.get("/api/agents/sim").json()["model"] == "mock-strong"
        assert client.delete("/api/agents/sim").status_code == 204
        assert client.get("/api/agents/sim").status_code == 404
        assert client.delete("/api/agents/sim").status_code == 404

    def test_registration_validation(self, client):
        assert client.post("/api/agents", json=agent_body(name="bad name!")).status_code == 422
        r = client.post("/api/agents", json=agent_body(allowed_tools=["nope"]))
        assert r.status_code == 400 and r.json()["error"] == "configuration_error"
        r = client.post("/api/agents", json=agent_body(provider="openai"))  # no API key configured
        assert r.status_code == 400 and "OPENAI_API_KEY" in r.json()["message"]
        assert client.post("/api/agents", json=agent_body(framework="langgraph")).status_code == 409

    def test_tool_catalogue(self, client):
        names = {t["name"] for t in client.get("/api/tools").json()}
        assert {"calculator", "read_file", "write_file", "send_email", "run_python"} <= names


class TestRuns:
    def test_run_and_inspect(self, client):
        client.post("/api/agents", json=agent_body())
        result = client.post("/api/runs", json={"agent": "sim", "task": "Calculate 12 * 7 + 3", "wait": True}).json()
        assert result["status"] == "succeeded" and result["answer"] == "The result is 87"

        detail = client.get(f"/api/runs/{result['run_id']}").json()
        assert [s["type"] for s in detail["steps"]] == ["decision", "tool", "decision", "final"]
        assert detail["steps"][1]["data"]["args"] == {"expression": "12 * 7 + 3"}

        analysis = client.get(f"/api/runs/{result['run_id']}/analysis").json()
        assert "without incidents" in analysis["summary"] and analysis["hallucination_flags"] == []

        runs = client.get("/api/runs", params={"status": "succeeded"}).json()
        assert [r["id"] for r in runs] == [result["run_id"]]
        assert client.get("/api/runs", params={"status": "failed"}).json() == []

    def test_background_run(self, client):
        client.post("/api/agents", json=agent_body())
        response = client.post("/api/runs", json={"agent": "sim", "task": "Say hello"})
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        wait_for(lambda: client.get(f"/api/runs/{run_id}").json()["status"] == "succeeded")

    def test_custom_limits_are_enforced(self, client):
        client.post("/api/agents", json=agent_body())
        r = client.post("/api/runs", json={"agent": "sim", "task": "Calculate 1 + 1", "wait": True,
                                           "limits": {"max_tool_calls": 0}}).json()
        assert r["status"] == "terminated" and r["termination_reason"] == "max_tool_calls"
        analysis = client.get(f"/api/runs/{r['run_id']}/analysis").json()
        assert "tool-call limit" in analysis["summary"]

    def test_error_responses(self, client):
        assert client.post("/api/runs", json={"agent": "ghost", "task": "x"}).status_code == 404
        assert client.post("/api/runs", json={"agent": "ghost", "task": ""}).status_code == 422
        assert client.get("/api/runs/nope").status_code == 404
        assert client.post("/api/runs/nope/resume").status_code == 404
        assert client.get("/api/runs/nope/analysis").status_code == 404

    def test_resume_of_finished_run_is_a_conflict(self, client):
        client.post("/api/agents", json=agent_body())
        run = client.post("/api/runs", json={"agent": "sim", "task": "Say hello", "wait": True}).json()
        assert client.post(f"/api/runs/{run['run_id']}/resume").status_code == 409

    def test_scripted_mock_agent_through_the_api(self, client):
        body = agent_body("scripted", provider="mock", config={"script": [
            {"tool": "calculator", "args": {"expression": "2+2"}}, {"final_answer": "4"}]})
        client.post("/api/agents", json=body)
        r = client.post("/api/runs", json={"agent": "scripted", "task": "x", "wait": True}).json()
        assert r["answer"] == "4"


class TestApprovalsOverHttp:
    def test_human_approves_via_api(self, client, container):
        client.post("/api/agents", json=agent_body())
        run_id = client.post("/api/runs", json={
            "agent": "sim", "task": "Send an email to bob@example.com with subject Hi and body Hello"}).json()["run_id"]
        wait_for(lambda: client.get("/api/approvals", params={"status": "pending"}).json())
        approval = client.get("/api/approvals", params={"status": "pending"}).json()[0]
        assert approval["tool"] == "send_email"
        assert client.get(f"/api/runs/{run_id}").json()["status"] == "awaiting_approval"
        assert container.outbox.sent == []

        decided = client.post(f"/api/approvals/{approval['id']}/decision", json={"approved": True, "reason": "ok"})
        assert decided.json()["status"] == "approved"
        wait_for(lambda: client.get(f"/api/runs/{run_id}").json()["status"] == "succeeded")
        assert container.outbox.sent[0]["to"] == "bob@example.com"
        assert client.post(f"/api/approvals/{approval['id']}/decision", json={"approved": False}).status_code == 409
        assert client.post("/api/approvals/nope/decision", json={"approved": True}).status_code == 404

        actions = {a["action"] for a in client.get("/api/audit", params={"run_id": run_id}).json()}
        assert {"approval_requested", "approved", "run_finished"} <= actions

    def test_human_denies_via_api(self, client, container):
        client.post("/api/agents", json=agent_body())
        run_id = client.post("/api/runs", json={
            "agent": "sim", "task": "Send an email to bob@example.com with subject Hi and body Hello"}).json()["run_id"]
        wait_for(lambda: client.get("/api/approvals", params={"status": "pending"}).json())
        approval = client.get("/api/approvals", params={"status": "pending"}).json()[0]
        client.post(f"/api/approvals/{approval['id']}/decision", json={"approved": False, "reason": "no"})
        wait_for(lambda: not container.runtime.is_active(run_id))
        assert container.outbox.sent == []


class TestApiAuthentication:
    @pytest.fixture
    def secured(self, tmp_path, settings):
        settings = settings.model_copy(update={"api_keys": "v-key:viewer,d-key:developer,a-key:admin"})
        container = build_container(settings, FAST)
        with TestClient(create_app(container)) as c:
            yield c
        container.close()

    def test_missing_or_wrong_key(self, secured):
        assert secured.get("/api/agents").status_code == 401
        assert secured.get("/api/agents", headers={"X-API-Key": "wrong"}).status_code == 401
        assert secured.get("/health").status_code == 200  # health stays public

    def test_roles(self, secured):
        viewer, developer, admin = ({"X-API-Key": k} for k in ("v-key", "d-key", "a-key"))
        assert secured.get("/api/agents", headers=viewer).status_code == 200
        assert secured.post("/api/agents", json=agent_body(), headers=viewer).status_code == 403
        assert secured.post("/api/agents", json=agent_body(), headers=developer).status_code == 201
        assert secured.post("/api/approvals/x/decision", json={"approved": True}, headers=developer).status_code == 403
        assert secured.post("/api/approvals/x/decision", json={"approved": True}, headers=admin).status_code == 404
        assert secured.delete("/api/agents/sim", headers=developer).status_code == 403
        assert secured.delete("/api/agents/sim", headers=admin).status_code == 204


class TestMemoryApi:
    def test_add_search_delete(self, client):
        client.post("/api/agents", json=agent_body())
        mid = client.post("/api/memory", json={"agent": "sim", "content": "Deploys happen on Tuesdays"}).json()["id"]
        found = client.get("/api/memory/search", params={"agent": "sim", "q": "when do deploys happen"}).json()
        assert found[0]["id"] == mid
        assert len(client.get("/api/memory", params={"agent": "sim"}).json()) == 1
        assert client.delete(f"/api/memory/{mid}").status_code == 204
        assert client.delete(f"/api/memory/{mid}").status_code == 404
        assert client.post("/api/memory", json={"agent": "ghost", "content": "x"}).status_code == 404


class TestEvaluationApi:
    def test_compare_two_agents(self, client, settings):
        notes = Path(settings.workspace_dir) / "notes"  # the 'core' dataset reads this file
        notes.mkdir(parents=True, exist_ok=True)
        (notes / "welcome.txt").write_text("Welcome to AgentGuard\n")
        client.post("/api/agents", json=agent_body("strong"))
        client.post("/api/agents", json=agent_body("weak", model="mock-weak", config={"error_rate": 0.5, "seed": 7}))
        assert client.get("/api/datasets").json()[0]["name"] == "core"

        started = client.post("/api/evaluations", json={"dataset": "core", "agents": ["strong", "weak"], "repeats": 2})
        assert started.status_code == 202
        eval_id = started.json()["id"]
        wait_for(lambda: client.get(f"/api/evaluations/{eval_id}").json()["status"] != "running", timeout=30)

        report = client.get(f"/api/evaluations/{eval_id}").json()
        assert report["status"] == "completed" and len(report["cases"]) == 2 * 7 * 2
        strong, weak = report["summary"]["strong"], report["summary"]["weak"]
        assert strong["task_completion_rate"] == 1.0 and strong["output_correctness_rate"] == 1.0
        assert strong["output_correctness_rate"] > weak["output_correctness_rate"]
        assert weak["hallucination_rate"] > strong["hallucination_rate"]
        for metric in ("tool_selection_accuracy", "tool_success_rate", "avg_duration_s", "avg_tokens",
                       "avg_cost_usd", "recovery_success_rate"):
            assert metric in strong
        assert client.get("/api/evaluations").json()[0]["id"] == eval_id
        # benchmark runs do not clutter the normal run list
        assert client.get("/api/runs").json() == []
        assert len(client.get("/api/runs", params={"include_eval": True, "limit": 500}).json()) == 28

    def test_unknown_dataset_or_agent(self, client):
        assert client.post("/api/evaluations", json={"dataset": "nope", "agents": ["a"]}).status_code == 404
        client.post("/api/agents", json=agent_body())
        assert client.post("/api/evaluations", json={"dataset": "core", "agents": ["ghost"]}).status_code == 404
        assert client.get("/api/evaluations/nope").status_code == 404


class TestMetrics:
    def test_dashboard_metrics(self, client):
        client.post("/api/agents", json=agent_body())
        client.post("/api/runs", json={"agent": "sim", "task": "Calculate 1 + 2", "wait": True})
        client.post("/api/runs", json={"agent": "sim", "task": "Calculate 1 / 0", "wait": True})
        m = client.get("/api/metrics").json()
        assert m["agents"] == 1 and m["runs_total"] == 2 and m["runs_by_status"]["succeeded"] == 2
        assert m["input_tokens"] > 0 and m["cost_usd"] > 0
        assert m["llm_latency"]["count"] == 4 and m["tool_stats"]["calculator"] == {"calls": 2, "failures": 1}


class TestPersistenceAcrossRestarts:
    def test_agents_and_runs_survive_a_restart(self, tmp_path, settings):
        file_settings = settings.model_copy(update={"database_url": f"sqlite:///{tmp_path / 'ag.db'}"})
        first = build_container(file_settings, FAST)
        with TestClient(create_app(first)) as c:
            c.post("/api/agents", json=agent_body())
            run_id = c.post("/api/runs", json={"agent": "sim", "task": "Say hello", "wait": True}).json()["run_id"]
        first.store.create_run("run_crashed", "sim", "t", {})
        first.store.update_run("run_crashed", status="running")  # a run that was mid-flight at shutdown

        second = build_container(file_settings, FAST)
        with TestClient(create_app(second)) as c:
            assert c.get("/api/agents").json()[0]["loaded"] is True  # adapter rebuilt from the database
            assert c.get(f"/api/runs/{run_id}").json()["status"] == "succeeded"
            assert c.get("/api/runs/run_crashed").json()["status"] == "interrupted"
            assert c.post("/api/runs", json={"agent": "sim", "task": "Say hello", "wait": True}).json()["status"] == "succeeded"
        second.close()


class TestDashboardServing:
    def test_static_dashboard_is_mounted_when_built(self, container, tmp_path, monkeypatch):
        (tmp_path / "dist").mkdir()
        (tmp_path / "dist" / "index.html").write_text("<html>dashboard</html>")
        monkeypatch.setenv("AGENTGUARD_DASHBOARD_DIR", str(tmp_path / "dist"))
        with TestClient(create_app(container)) as c:
            assert "dashboard" in c.get("/").text
            assert c.get("/api/agents").status_code == 200  # the API is not shadowed
