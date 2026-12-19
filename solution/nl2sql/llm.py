"""Minimal client for OpenAI-compatible chat APIs (Groq by default), standard library only.

- Rate limits: on HTTP 429 the client waits for the delay announced by the server when it is short
  (tokens-per-minute limit) and otherwise falls back to the next model of the chain (daily quota of
  that model exhausted). Each Groq model has its own quota.
- Every call is appended to logs/llm_calls.jsonl (model, purpose, tokens, latency) for cost and
  latency reporting. Prompts and answers are NOT logged (they may contain personal data).
- The API key is read from the environment or from solution/.env; it is never printed.
- Second provider: when every model of the chain fails, the "provider:model" entries of LLM_FALLBACK
  (default gemini:gemini-2.5-flash) are tried, if their key is set (GEMINI_API_KEY / LLM_FALLBACK_KEY).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SOL = Path(__file__).resolve().parents[1]
LOG = SOL / "logs" / "llm_calls.jsonl"

PROVIDERS = {
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions", "key_env": "GROQ_API_KEY"},
    # second provider, used only when every Groq model of the chain is unavailable (quota, outage)
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
               "key_env": "GEMINI_API_KEY"},
    # any other OpenAI-compatible endpoint (Azure OpenAI, Mistral, a self-hosted vLLM…)
    "compat": {"url": os.getenv("LLM_FALLBACK_URL", ""), "key_env": "LLM_FALLBACK_KEY"},
}
# "provider:model" entries appended to every chain; skipped silently when the provider has no key.
FALLBACK = [m.strip() for m in os.getenv("LLM_FALLBACK", "gemini:gemini-2.5-flash").split(",") if m.strip()]
DEFAULT_CHAIN = [m.strip() for m in os.getenv(
    "LLM_MODELS", "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b").split(",") if m.strip()]
_CACHE_PATH = Path(os.environ["LLM_CACHE"]) if os.getenv("LLM_CACHE") else None
CACHE = (json.loads(_CACHE_PATH.read_text(encoding="utf-8")) if _CACHE_PATH and _CACHE_PATH.exists()
         else ({} if _CACHE_PATH else None))
MAX_WAIT_S = 70            # waits up to this long for a per-minute limit; longer = daily quota → next model


class LLMError(RuntimeError):
    pass


def _env_key(name: str) -> str:
    if os.getenv(name):
        return os.environ[name]
    env = SOL / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise LLMError(f"{name} is not set (environment or solution/.env)")


def _retry_after(err: urllib.error.HTTPError) -> float:
    h = {k.lower(): v for k, v in err.headers.items()}
    if "retry-after" in h:
        try:
            return float(h["retry-after"])
        except ValueError:
            pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", err.read().decode("utf-8", "ignore") if err.fp else "")
    return (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else 999.0


@dataclass
class Reply:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float

    def json(self):
        return parse_json(self.text)


def parse_json(text: str):
    """Parse a JSON object/array, tolerating ```json fences or text around it."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
        end = max(t.rfind("}"), t.rfind("]"))
        if start >= 0 and end > start:
            return json.loads(t[start:end + 1])
        raise


def chat(messages: list[dict], *, purpose: str, models: list[str] | None = None, temperature: float = 0.0,
         max_tokens: int = 4096, json_mode: bool = False, reasoning_effort: str | None = "low",
         provider: str = "groq", timeout: float = 120, max_wait: float = MAX_WAIT_S) -> Reply:
    chain = models or DEFAULT_CHAIN
    ckey = None
    if CACHE is not None:                                   # opt-in (LLM_CACHE=path): replays for benchmarks
        ckey = hashlib.sha256(json.dumps([chain, messages, temperature, json_mode], ensure_ascii=False)
                              .encode("utf-8")).hexdigest()[:24]
        if ckey in CACHE:
            return Reply(**CACHE[ckey], seconds=0.0)
    last_err = None
    for entry in [f"{provider}:{m}" for m in chain] + FALLBACK:
        prov, model = entry.split(":", 1) if entry.split(":", 1)[0] in PROVIDERS else (provider, entry)
        cfg = PROVIDERS[prov]
        try:
            key = _env_key(cfg["key_env"])
        except LLMError as e:
            if prov == provider:                        # the main provider must be configured
                raise
            last_err = last_err or e
            continue                                    # optional fallback without key: skipped
        if not cfg["url"]:
            continue
        body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if reasoning_effort and prov == "groq" and model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = reasoning_effort
        if prov == "groq" and model.startswith("qwen/"):
            body["reasoning_format"] = "hidden"             # keep <think> blocks out of the answer
        for attempt in range(4):
            req = urllib.request.Request(cfg["url"], data=json.dumps(body).encode("utf-8"), headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "mnt-hr-assistant/1.0"})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    d = json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    wait = _retry_after(e)
                    if wait <= max_wait:
                        time.sleep(wait + 0.5)
                        continue
                    last_err = LLMError(f"{model}: quota exhausted (retry in {wait:.0f}s)")
                    break                                   # next model
                if e.code in (500, 502, 503) and attempt < 3:
                    time.sleep(2 * (attempt + 1))
                    continue
                last_err = LLMError(f"{model}: HTTP {e.code} {e.read()[:300]!r}")
                break
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = LLMError(f"{model}: {e}")
                time.sleep(2 * (attempt + 1))
                continue
            secs = time.perf_counter() - t0
            u = d.get("usage", {})
            rep = Reply(d["choices"][0]["message"].get("content") or "", model,
                        u.get("prompt_tokens", 0), u.get("completion_tokens", 0), secs)
            LOG.parent.mkdir(exist_ok=True)
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "purpose": purpose, "model": model,
                                    "prompt_tokens": rep.prompt_tokens, "completion_tokens": rep.completion_tokens,
                                    "seconds": round(secs, 3)}) + "\n")
            if ckey is not None:
                CACHE[ckey] = {"text": rep.text, "model": model, "prompt_tokens": rep.prompt_tokens,
                               "completion_tokens": rep.completion_tokens}
                _CACHE_PATH.write_text(json.dumps(CACHE, ensure_ascii=False), encoding="utf-8")
            return rep
    raise last_err or LLMError("no model available")


def chat_json(messages: list[dict], *, purpose: str, retries: int = 2, **kw):
    """chat() + JSON parsing, re-asking once if the answer is not valid JSON."""
    for i in range(retries + 1):
        rep = chat(messages, purpose=purpose, json_mode=True, **kw)
        try:
            return rep.json(), rep
        except (json.JSONDecodeError, ValueError):
            if i == retries:
                raise LLMError(f"invalid JSON from {rep.model}: {rep.text[:200]!r}")
            messages = messages + [{"role": "assistant", "content": rep.text},
                                   {"role": "user", "content": "Réponds uniquement par un objet JSON valide."}]
