"""HTTP API of the HR assistant.

    uvicorn app.main:app --port 8000        (from solution/)

POST /chat      {"session_id", "user": {"employee_id", "role"}, "message"}
POST /feedback  {"session_id", "user", "message_id", "rating", "correction"?}
GET  /knowledge?employee_id=&role=hr_admin       knowledge learned from feedback
POST /knowledge/review {"user", "kind": proposal|glossary|rule, "ref", "action": approve|reject}
GET  /health
GET  /metrics?since=&until=   monitoring indicators (JSON)    GET /dashboard   same, as a page
GET  /ui  (or /)              test page: chat as a chosen persona, sources, SQL, feedback

Note: in this challenge the caller's identity comes in the request body (that is the evaluation
contract). In production it would come from the SSO token, never from the client.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app import auth, monitoring
from settings import db_url
from app.assistant import Assistant

DSN = db_url("api")
STATE: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE["assistant"] = a = Assistant(DSN)
    a.warmup()                                   # models loaded before the first request
    yield


app = FastAPI(title="MedNumTrust HR Assistant", lifespan=lifespan)


class User(BaseModel):
    employee_id: int
    role: str


class ChatIn(BaseModel):
    session_id: str = Field(max_length=200)
    user: User
    message: str = Field(max_length=4000)


class FeedbackIn(BaseModel):
    session_id: str | None = None
    user: User | None = None
    message_id: str | None = None
    rating: int | None = None
    correction: str | None = Field(default=None, max_length=2000)


def _auth(authorization: str | None, user: dict | None) -> None:
    """AUTH_MODE=token: the body's user must be the authenticated identity (see app/auth.py)."""
    try:
        auth.check(authorization, user)
    except auth.AuthError as e:
        raise HTTPException(e.status, e.detail)


def _admin_only(authorization: str | None) -> None:
    """Monitoring is aggregate-only, but in token mode it is still restricted to hr_admin."""
    if auth.mode() == "token":
        try:
            claims = auth.verify((authorization or " ").split(" ", 1)[1].strip())
        except (auth.AuthError, IndexError):
            raise HTTPException(401, "missing or invalid bearer token")
        if claims.get("role") != "hr_admin":
            raise HTTPException(403, "hr_admin only")


@app.get("/health")
def health():
    return {"status": "ok", "ready": "assistant" in STATE, "auth_mode": auth.mode()}


@app.post("/chat")
def chat(body: ChatIn, authorization: str | None = Header(default=None)):
    _auth(authorization, body.user.model_dump())
    try:
        return STATE["assistant"].chat(body.session_id, body.user.model_dump(), body.message)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/feedback")
def feedback(body: FeedbackIn, authorization: str | None = Header(default=None)):
    """Stores the rating and turns a correction into knowledge (glossary / rule) after anti-poisoning checks."""
    if body.user is None:
        raise HTTPException(400, "user is required")
    _auth(authorization, body.user.model_dump())
    try:
        return STATE["assistant"].feedback(session_id=body.session_id, user=body.user.model_dump(),
                                           message_id=body.message_id, rating=body.rating, correction=body.correction)
    except ValueError as e:
        raise HTTPException(400, str(e))


class ReviewIn(BaseModel):
    user: User
    kind: str
    ref: str
    action: str


@app.get("/knowledge")
def knowledge(employee_id: int, role: str, authorization: str | None = Header(default=None)):
    _auth(authorization, {"employee_id": employee_id, "role": role})
    """Knowledge learned from feedback (hr_admin only): what users taught, with its status."""
    try:
        return STATE["assistant"].list_learned({"employee_id": employee_id, "role": role})
    except PermissionError as e:
        raise HTTPException(403, str(e))


@app.post("/knowledge/review")
def knowledge_review(body: ReviewIn, authorization: str | None = Header(default=None)):
    _auth(authorization, body.user.model_dump())
    """hr_admin approves a pending item or withdraws a learned one (unlearning without SQL)."""
    try:
        return STATE["assistant"].review_learned(body.user.model_dump(), body.kind, body.ref, body.action)
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/metrics")
def metrics(since: str | None = None, until: str | None = None, authorization: str | None = Header(default=None)):
    _admin_only(authorization)
    a = STATE.get("assistant")
    return monitoring.compute(since, until, db_conn=a.memory.conn if a else None)


UI_PAGE = Path(__file__).with_name("static") / "chat.html"


@app.get("/", include_in_schema=False)
@app.get("/ui", response_class=HTMLResponse)
def ui():
    """Test page: chat with persona choice, sources, SQL, feedback and (hr_admin) knowledge review.
    It only calls the public endpoints above, so it gets exactly the same rights and guardrails."""
    return HTMLResponse(UI_PAGE.read_text(encoding="utf-8"))


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(since: str | None = None, until: str | None = None, authorization: str | None = Header(default=None)):
    return monitoring.dashboard_html(metrics(since, until, authorization))
