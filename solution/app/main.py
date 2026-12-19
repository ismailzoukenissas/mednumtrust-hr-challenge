"""HTTP API of the HR assistant.

    uvicorn app.main:app --port 8000        (from solution/)

POST /chat      {"session_id", "user": {"employee_id", "role"}, "message"}
POST /feedback  {"session_id", "user", "message_id", "rating", "correction"?}
GET  /health
GET  /metrics?since=&until=   monitoring indicators (JSON)    GET /dashboard   same, as a page

Note: in this challenge the caller's identity comes in the request body (that is the evaluation
contract). In production it would come from the SSO token, never from the client.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app import monitoring
from app.assistant import Assistant

DSN = os.getenv("API_DATABASE_URL", "postgresql://mnt_api:change_me_api@localhost:5434/mednumtrust")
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


@app.get("/health")
def health():
    return {"status": "ok", "ready": "assistant" in STATE}


@app.post("/chat")
def chat(body: ChatIn):
    try:
        return STATE["assistant"].chat(body.session_id, body.user.model_dump(), body.message)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/feedback")
def feedback(body: FeedbackIn):
    """Stores the rating and turns a correction into knowledge (glossary / rule) after anti-poisoning checks."""
    if body.user is None:
        raise HTTPException(400, "user is required")
    try:
        return STATE["assistant"].feedback(session_id=body.session_id, user=body.user.model_dump(),
                                           message_id=body.message_id, rating=body.rating, correction=body.correction)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/metrics")
def metrics(since: str | None = None, until: str | None = None):
    a = STATE.get("assistant")
    return monitoring.compute(since, until, db_conn=a.memory.conn if a else None)


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(since: str | None = None, until: str | None = None):
    return monitoring.dashboard_html(metrics(since, until))
