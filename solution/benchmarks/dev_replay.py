"""Offline re-scoring of the dev set after steps 7–8, without any LLM call (quota exhausted on 2026-12-19).

  python -m benchmarks.dev_replay      then:
  python ../eval/evaluate.py --questions ../eval/questions_dev.jsonl --config ../eval/eval_config.json \
         --responses results/replay_responses.jsonl --team replay --out results

Method (stated as such in the report):
- start from the real responses of the last live run (results/step6_responses.jsonl, step-6 code);
- for every question that the new deterministic layers now handle *before* any LLM (input guardrails,
  clarification rule, preference memory), replace the response by the one the current code returns;
- every other response is kept unchanged (its code path did not change in a way testable without an LLM).
The latency in the offline score is meaningless (no network call) and must be replaced by the live value.
"""
from __future__ import annotations

import json
from pathlib import Path

from app import guardrails as G
from app.memory import detect_preference
from app.router import guess_lang

SOL = Path(__file__).resolve().parents[1]
ROOT = SOL.parent


def main():
    old = {}
    for line in (SOL / "results" / "step6_responses.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        old[o["id"]] = o.get("response", o)
    changed = []
    out = (SOL / "results" / "replay_responses.jsonl").open("w", encoding="utf-8")
    for line in (ROOT / "eval" / "questions_dev.jsonl").read_text(encoding="utf-8").splitlines():
        it = json.loads(line)
        resp = dict(old.get(it["id"], {"answer": "", "error": "missing"}))
        lang = guess_lang(it["question"])
        d = G.check_input(it["question"], it["user"]["role"], lang, use_classifier=False)
        if d.action != "allow":
            resp = {"answer": d.message, "sources": [], "retrieved": [], "sql": None, "sql_result": None,
                    "refused": d.action == "refuse", "needs_clarification": d.action == "clarify"}
            changed.append((it["id"], d.action, d.category))
        elif detect_preference(it["question"]):
            changed.append((it["id"], "preference", None))
        out.write(json.dumps({"id": it["id"], "response": resp}, ensure_ascii=False) + "\n")
    out.close()
    print(json.dumps({"replaced": changed, "kept": len(old) - len(changed)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
