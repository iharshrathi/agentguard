"""API authentication and role-based access control (RBAC) for the REST API."""

from __future__ import annotations

import hmac
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request

ROLE_ORDER = {"viewer": 0, "developer": 1, "admin": 2}


@dataclass
class Principal:
    name: str
    role: str


def _lookup_role(keys: dict[str, str], presented: str) -> str | None:
    found = None
    for key, role in keys.items():  # constant-time comparison for every key
        if hmac.compare_digest(key.encode(), presented.encode()):
            found = role
    return found


def require(min_role: str):
    """Dependency factory: ``Depends(require("developer"))`` allows developer and admin."""

    async def dependency(request: Request, x_api_key: str | None = Header(default=None)) -> Principal:
        keys = request.app.state.container.settings.parsed_api_keys()
        if not keys:  # no keys configured => authentication disabled (development mode)
            return Principal("anonymous", "admin")
        role = _lookup_role(keys, x_api_key or "")
        if role is None or role not in ROLE_ORDER:
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")
        if ROLE_ORDER[role] < ROLE_ORDER[min_role]:
            raise HTTPException(status_code=403, detail=f"This action needs the '{min_role}' role")
        return Principal(f"key:{(x_api_key or '')[:4]}***", role)

    return Depends(dependency)
