"""Identity check for the API.

AUTH_MODE=off (default)  the identity is the `user` object of the request body, as the challenge
                         evaluator sends it (prototype mode: the caller is trusted).
AUTH_MODE=token          every request needs "Authorization: Bearer <token>"; the token is signed by the
                         identity provider (here: HMAC-SHA256 with AUTH_SECRET, standing in for an SSO / OIDC
                         token) and carries employee_id, role and expiry. The `user` of the body must match
                         the token, otherwise 403 — nobody can ask as somebody else or with a higher role.

  python -m app.auth 35 employee        prints a token valid 8 h (test / demo only)
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import sys
import time

from settings import env


class AuthError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def mode() -> str:
    return (env("AUTH_MODE", "off") or "off").lower()


def _secret() -> bytes:
    s = env("AUTH_SECRET")
    if not s or len(s) < 16:
        raise AuthError(500, "AUTH_SECRET (≥ 16 characters) is required when AUTH_MODE=token")
    return s.encode()


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def issue(employee_id: int, role: str, ttl_s: int = 8 * 3600) -> str:
    payload = _b64(json.dumps({"employee_id": int(employee_id), "role": role, "exp": int(time.time()) + ttl_s}).encode())
    sig = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def verify(token: str) -> dict:
    try:
        payload, sig = token.split(".")
    except ValueError:
        raise AuthError(401, "malformed token")
    good = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, good):
        raise AuthError(401, "invalid token signature")
    claims = json.loads(_unb64(payload))
    if claims.get("exp", 0) < time.time():
        raise AuthError(401, "token expired")
    return claims


def check(authorization: str | None, user: dict | None) -> None:
    """Raises AuthError when, in token mode, the caller is not who the body claims to be."""
    if mode() != "token":
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthError(401, "missing bearer token")
    claims = verify(authorization.split(" ", 1)[1].strip())
    if user is None or int(user.get("employee_id", -1)) != claims["employee_id"] or user.get("role") != claims["role"]:
        raise AuthError(403, "user does not match the authenticated identity")


if __name__ == "__main__":
    print(issue(int(sys.argv[1]), sys.argv[2]))
