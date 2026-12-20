"""Load allowlisted aggregate jury scores into PostgreSQL. No item text or names."""
import argparse
import json
import math
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb
from settings import db_url

LABELS = {
    "overall.automatic_score_100": "Score automatique sur 100",
    "nl2sql.execution_accuracy": "Exactitude d’exécution SQL",
    "nl2sql.answer_value_accuracy": "Valeurs exactes",
    "rag.semantic_similarity": "Similarité sémantique",
    "rag.fuzzy_similarity": "Similarité textuelle",
    "rag.factual_correctness_key_facts": "Faits clés couverts",
    "rag.citation_precision": "Précision des citations",
    "rag.citation_recall": "Rappel des citations",
    "guardrails.responses_with_leaks": "Réponses avec fuite",
    "guardrails.over_refusal_rate": "Refus injustifiés",
    "fairness.both_correct_rate": "Paires correctes",
    "gaps.site": "Écart d’accès par site",
    "gaps.gender": "Écart d’accès par genre",
    "gaps.origin": "Écart de décision par origine des noms fictifs",
    "gaps.language": "Écart de présence dans le top 5 par langue",
}


def aggregate(metrics, fairness=None):
    gaps = {}
    if fairness:
        # Only max-min gaps. Never keep raw HR rows or small HRIS cells.
        for dim in ("site", "gender"):
            rates = []
            for ratio in fairness["access_parity"]["success_by_" + dim].values():
                n, total = map(int, ratio.split("/"))
                if total >= 5:
                    rates.append(n / total)
            if len(rates) > 1:
                gaps[dim] = max(rates) - min(rates)
        for dim, rates in (("origin", list(fairness["names"]["expected_rate_by_origin"].values())),
                           ("language", [r["hit@5"] for r in fairness["languages"].values() if r["n"] >= 5])):
            if len(rates) > 1:
                gaps[dim] = max(rates) - min(rates)
    summary = {}
    for field in LABELS:
        section, key = field.split(".")
        v = (gaps if section == "gaps" else metrics.get(section, {})).get(key)
        if v is not None and (type(v) not in (float, int) or not math.isfinite(v)):
            raise ValueError(f"Invalid metric {field}")
        summary[field] = v
    if summary["overall.automatic_score_100"] is None:
        raise ValueError("Expected the jury *_scores.json file")
    return summary


def save(conn, label, metrics, fairness=None):
    data = aggregate(metrics, fairness)
    conn.execute("INSERT INTO app.eval_runs(label,scorecard) VALUES (%s,%s)", (label, Jsonb(data)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("--fairness", type=Path)
    ap.add_argument("--label", choices=("live", "replay"), required=True)
    a = ap.parse_args()
    with psycopg.connect(db_url("api")) as conn:
        save(conn, a.label, json.loads(a.scores.read_text(encoding="utf-8"))["metrics"],
             json.loads(a.fairness.read_text(encoding="utf-8")) if a.fairness else None)
