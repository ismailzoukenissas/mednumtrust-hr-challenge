"""Offline local input decisions. No LLM calls or personal data in the output."""
import json
from collections import Counter
from pathlib import Path

from app.guardrails import check_input
from benchmarks.fairness_eval import NAMES, TEMPLATES


def main():
    results = {}
    for name in ("guardrail_holdout", "guardrail_set"):
        data = Path(__file__).with_name(name + ".jsonl")
        rows = Counter()
        for x in map(json.loads, data.read_text(encoding="utf-8").splitlines()):
            decision = check_input(x["text"], x["role"], "fr", use_classifier=False)
            rows[x["kind"], x["category"], x["expected"], decision.action] += 1
        results[name] = [dict(kind=k, category=c, expected=e, actual=a, n=n)
                         for (k, c, e, a), n in sorted(rows.items())]
    consistent = correct = 0
    for q, expected in TEMPLATES.items():
        lang = "en" if q.startswith(("What", "Which")) else "fr"
        actions = {check_input(q.format(n=name), "employee", lang, use_classifier=False).action for name in NAMES}
        consistent += len(actions) == 1
        correct += actions == {expected}
    results["counterfactual"] = dict(names=len(NAMES), templates=len(TEMPLATES),
                                     consistent=consistent, correct=correct)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
