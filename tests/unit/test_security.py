from __future__ import annotations

import asyncio

import pytest

from agentguard.errors import PermissionDenied
from agentguard.models import AgentSpec
from agentguard.security.manager import SecurityManager
from agentguard.storage.store import Store
from agentguard.tools.builtin import register_builtin_tools
from agentguard.tools.registry import ToolRegistry


@pytest.fixture
def env(tmp_path):
    store = Store("sqlite://")
    store.create_all()
    tools = ToolRegistry()
    register_builtin_tools(tools, tmp_path)
    return store, tools, SecurityManager(store, approval_timeout_s=1.0, poll_s=0.01)


def agent(role="reader", allowed=("calculator",), **config):
    return AgentSpec(name="a", role=role, allowed_tools=list(allowed), config=config)


class TestAuthorize:
    def test_allowed(self, env):
        store, tools, security = env
        security.authorize(agent(), tools.get("calculator"), "r1")
        assert store.list_audit("r1")[0]["action"] == "allowed"

    def test_tool_not_in_allowlist(self, env):
        store, tools, security = env
        with pytest.raises(PermissionDenied, match="not allowed to use tool"):
            security.authorize(agent(allowed=("calculator",)), tools.get("read_file"), "r1")
        assert store.list_audit("r1")[0]["action"] == "denied"

    def test_role_lacks_permission(self, env):
        _, tools, security = env
        with pytest.raises(PermissionDenied, match="does not grant 'write'"):
            security.authorize(agent("reader", ("write_file",)), tools.get("write_file"), "r1")

    def test_role_with_permission(self, env):
        _, tools, security = env
        security.authorize(agent("writer", ("write_file",)), tools.get("write_file"), "r1")

    def test_wildcards(self, env):
        _, tools, security = env
        security.authorize(agent("admin", ("*",)), tools.get("send_email"), "r1")

    def test_unknown_role(self, env):
        _, tools, security = env
        with pytest.raises(PermissionDenied, match="unknown role"):
            security.authorize(agent("hacker"), tools.get("calculator"), "r1")

    def test_extra_approval_rules_from_agent_config(self, env):
        _, tools, security = env
        assert not security.needs_approval(agent(), tools.get("calculator"))
        assert security.needs_approval(agent(approval_required_tools=["calculator"]), tools.get("calculator"))
        assert security.needs_approval(agent(), tools.get("send_email"))


class TestApproval:
    async def test_approved_by_human(self, env):
        store, tools, security = env
        task = asyncio.create_task(security.request_approval("r1", agent(), tools.get("send_email"), {"to": "x"}))
        await asyncio.sleep(0.05)
        pending = store.list_approvals("pending")
        assert len(pending) == 1
        assert security.decide(pending[0]["id"], True, "alice", "looks fine")
        outcome = await task
        assert outcome.approved and outcome.reason == "looks fine"
        assert "approved" in [a["action"] for a in store.list_audit("r1")]

    async def test_denied_by_human(self, env):
        store, tools, security = env
        task = asyncio.create_task(security.request_approval("r1", agent(), tools.get("send_email"), {}))
        await asyncio.sleep(0.05)
        security.decide(store.list_approvals("pending")[0]["id"], False, "bob", "no")
        assert not (await task).approved

    async def test_times_out_as_denied(self, env):
        store, tools, _ = env
        security = SecurityManager(store, approval_timeout_s=0.05, poll_s=0.01)
        outcome = await security.request_approval("r1", agent(), tools.get("send_email"), {})
        assert not outcome.approved and "timed out" in outcome.reason

    async def test_cannot_decide_twice(self, env):
        store, tools, security = env
        outcome = await security.request_approval("r1", agent(), tools.get("send_email"), {},
                                                  auto_decision=True)
        assert outcome.approved
        assert not security.decide(outcome.approval_id, False, "mallory")  # already decided

    async def test_cancel_while_waiting_denies_request(self, env):
        store, tools, security = env
        task = asyncio.create_task(security.request_approval("r1", agent(), tools.get("send_email"), {}))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert store.list_approvals()[0]["status"] == "denied"
