"""Permission and Security Manager: RBAC for agents, human approvals, audit trail."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from agentguard.errors import PermissionDenied
from agentguard.models import AgentSpec
from agentguard.storage.store import Store
from agentguard.tools.registry import Tool
from agentguard.utils import truncate

# role -> permissions it grants. A tool declares ONE permission ("read", "write", ...).
DEFAULT_ROLES: dict[str, set[str]] = {
    "reader": {"read"},
    "writer": {"read", "write"},
    "operator": {"read", "write", "execute", "notify"},
    "admin": {"*"},
}


@dataclass
class ApprovalOutcome:
    approved: bool
    approval_id: str
    reason: str = ""


def _safe(args: dict[str, Any]) -> dict[str, Any]:
    """Shorten long values before they go into the audit log."""
    return {k: truncate(str(v), 300) for k, v in args.items()}


class SecurityManager:
    def __init__(
        self,
        store: Store,
        roles: dict[str, set[str]] | None = None,
        approval_timeout_s: float = 300.0,
        poll_s: float = 0.25,
    ):
        self.store = store
        self.roles = roles or DEFAULT_ROLES
        self.approval_timeout_s = approval_timeout_s
        self.poll_s = poll_s

    # ---- authorisation -----------------------------------------------------
    def authorize(self, agent: AgentSpec, tool: Tool, run_id: str) -> None:
        """Raise ``PermissionDenied`` unless the agent may use this tool. Always audited.

        Two independent checks must both pass:
        1. the tool is on the agent's allow-list, and
        2. the agent's role grants the permission the tool requires.
        """
        reason = self._denial_reason(agent, tool)
        if reason:
            self.store.add_audit("denied", run_id=run_id, agent=agent.name, tool=tool.name,
                                 detail={"reason": reason})
            raise PermissionDenied(reason)
        self.store.add_audit("allowed", run_id=run_id, agent=agent.name, tool=tool.name)

    def _denial_reason(self, agent: AgentSpec, tool: Tool) -> str | None:
        if "*" not in agent.allowed_tools and tool.name not in agent.allowed_tools:
            return f"Agent '{agent.name}' is not allowed to use tool '{tool.name}'"
        granted = self.roles.get(agent.role)
        if granted is None:
            return f"Agent '{agent.name}' has unknown role '{agent.role}'"
        if "*" not in granted and tool.spec.permission not in granted:
            return (f"Role '{agent.role}' does not grant '{tool.spec.permission}' "
                    f"permission needed by '{tool.name}'")
        return None

    # ---- human approval ----------------------------------------------------
    @staticmethod
    def needs_approval(agent: AgentSpec, tool: Tool) -> bool:
        extra = agent.config.get("approval_required_tools", [])
        return tool.spec.requires_approval or tool.name in extra

    async def request_approval(
        self, run_id: str, agent: AgentSpec, tool: Tool, args: dict[str, Any],
        *, auto_decision: bool | None = None,
    ) -> ApprovalOutcome:
        """Create a pending approval and wait for a human decision (or time out).

        ``auto_decision`` is ONLY for automated benchmarks; the decision is still recorded
        and audited so it can never happen silently.
        """
        approval_id = self.store.create_approval(run_id, agent.name, tool.name, args)
        self.store.add_audit("approval_requested", run_id=run_id, agent=agent.name, tool=tool.name,
                             detail={"approval_id": approval_id, "args": _safe(args)})
        if auto_decision is not None:
            status = "approved" if auto_decision else "denied"
            self.store.decide_approval(approval_id, status, "auto(benchmark)", "automatic decision")
        try:
            outcome = await self._wait(approval_id)
        except asyncio.CancelledError:
            self.store.decide_approval(approval_id, "denied", "system", "run cancelled")
            raise
        self.store.add_audit(
            "approved" if outcome.approved else "approval_denied",
            run_id=run_id, agent=agent.name, tool=tool.name,
            detail={"approval_id": approval_id, "reason": outcome.reason},
        )
        return outcome

    async def _wait(self, approval_id: str) -> ApprovalOutcome:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.approval_timeout_s
        while True:
            row = self.store.get_approval(approval_id)
            if row and row["status"] != "pending":
                return ApprovalOutcome(row["status"] == "approved", approval_id, row.get("reason") or "")
            if loop.time() >= deadline:
                self.store.decide_approval(approval_id, "denied", "system", "approval timed out")
                continue  # re-read: a human may have decided at the very last moment
            await asyncio.sleep(self.poll_s)

    def decide(self, approval_id: str, approved: bool, decided_by: str, reason: str = "") -> bool:
        """Record a human decision. Returns False if it was unknown or already decided."""
        status = "approved" if approved else "denied"
        return self.store.decide_approval(approval_id, status, decided_by, reason)
