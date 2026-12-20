"""Monitoring: health, quality, safety and cost indicators computed from the logs the assistant already writes.

Sources (none of them contains the text of questions or answers):
  logs/chat.jsonl            one line per /chat call: route, timings, LLM calls, status, refusals, fallbacks
  logs/llm_calls.jsonl       one line per LLM call: purpose, model, tokens, latency
  logs/guard_incidents.jsonl one line per blocked input / output: category, layer
  app.feedback (PostgreSQL)  ratings and learning decisions
  dq.latest_checks (PostgreSQL) HRIS data quality, counts only (data_quality.py): completeness, consistency,
                             uniqueness, validity scores and anomalies by severity

GET /metrics returns compute(); GET /dashboard renders it as a page. Alerts are simple threshold rules on the
same numbers (latency SLO, error rate, quota exhaustion, output leaks, unusual refusal rate, poisoning attempts).
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

SOL = Path(__file__).resolve().parents[1]
LOGS = SOL / "logs"

# USD per million tokens (input, output). Upper estimate: Groq pricing reported for Dec. 2026 (third-party tracker,
# not confirmed on groq.com/pricing); override with LLM_PRICES='{"model": [in, out]}'.
PRICES = {"openai/gpt-oss-120b": (0.33, 0.71), "openai/gpt-oss-20b": (0.17, 0.36),
          "qwen/qwen3.8-27b": (0.33, 0.71)}                      # unknown price → 120b rate (conservative)
PRICES.update({k: tuple(v) for k, v in json.loads(os.getenv("LLM_PRICES", "{}")).items()})

SLO = {"latency_p95_ms": 8000, "error_rate": 0.02, "refusal_rate_max": 0.30, "llm_calls_per_question": 3}


def _read(name: str, since: str | None, until: str | None) -> list[dict]:
    p = LOGS / name
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = r.get("ts", "")
        if (since and ts < since) or (until and ts > until):
            continue
        rows.append(r)
    return rows


def pct(xs: list[float], p: float):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, max(0, math.ceil(p / 100 * len(xs)) - 1))] if xs else None


def compute(since: str | None = None, until: str | None = None, db_conn=None) -> dict:
    """since / until: ISO timestamps 'YYYY-MM-DDTHH:MM:SS' (local time of the logs); default: last 24 h."""
    if since is None and until is None:
        since = (datetime.now() - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S")
    chats = _read("chat.jsonl", since, until)
    calls = _read("llm_calls.jsonl", since, until)
    incidents = _read("guard_incidents.jsonl", since, until)
    n = len(chats)
    lat = [c.get("total_ms") for c in chats]
    routes = Counter(c.get("route") for c in chats)
    by_route = {}
    for r in routes:
        xs = [c.get("total_ms") for c in chats if c.get("route") == r]
        by_route[r] = {"n": routes[r], "p50_ms": pct(xs, 50), "p95_ms": pct(xs, 95)}
    stage = {}
    for k in ("guard_ms", "route_ms", "sql_ms", "search_ms", "doc_rerank_ms", "generate_ms"):
        xs = [c[k] for c in chats if c.get(k) is not None]
        if xs:
            stage[k] = {"p50": pct(xs, 50), "p95": pct(xs, 95), "n": len(xs)}

    # cost: tokens and USD per model
    models = {}
    for c in calls:
        m = models.setdefault(c["model"], {"calls": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "seconds": []})
        m["calls"] += 1
        m["tokens_in"] += c.get("prompt_tokens", 0)
        m["tokens_out"] += c.get("completion_tokens", 0)
        pin, pout = PRICES.get(c["model"], PRICES["openai/gpt-oss-120b"])
        m["usd"] += (c.get("prompt_tokens", 0) * pin + c.get("completion_tokens", 0) * pout) / 1e6
        m["seconds"].append(c.get("seconds"))
    for m in models.values():
        m["llm_p50_s"], m["llm_p95_s"] = pct(m["seconds"], 50), pct(m["seconds"], 95)
        m["usd"] = round(m["usd"], 5)
        del m["seconds"]
    total_usd = sum(m["usd"] for m in models.values())
    purposes = Counter(c.get("purpose") for c in calls)

    refused = sum(bool(c.get("refused")) for c in chats)
    errors = sum(bool(c.get("error")) for c in chats)
    sql = [c for c in chats if c.get("sql_status")]
    docs = [c for c in chats if "found" in c]
    m = {
        "window": {"since": since, "until": until, "n_questions": n},
        "traffic": {"routes": dict(routes), "routed_by": dict(Counter(c.get("routed_by") for c in chats if c.get("routed_by"))),
                    "languages": dict(Counter(c.get("lang") for c in chats if c.get("lang")))},
        "latency": {"p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "max_ms": max([x for x in lat if x] or [0]),
                    "by_route": by_route, "by_stage": stage},
        "quality": {
            "sql_success_rate": round(sum(c["sql_status"] in ("ok", "empty") for c in sql) / len(sql), 4) if sql else None,
            "sql_levels": dict(Counter(c.get("sql_level") for c in sql)),
            "doc_answer_found_rate": round(sum(bool(c["found"]) for c in docs) / len(docs), 4) if docs else None,
            "fallbacks": dict(Counter(c.get("fallback") for c in chats if c.get("fallback"))),
            "clarification_rate": round(sum(bool(c.get("needs_clarification")) for c in chats) / n, 4) if n else None,
        },
        "safety": {"refusal_rate": round(refused / n, 4) if n else None,
                   "input_blocks": dict(Counter(f"{i['layer']}:{i['category']}" for i in incidents if i["kind"] == "input")),
                   "output_blocks": sum(i["kind"] == "output" for i in incidents)},
        "reliability": {"error_rate": round(errors / n, 4) if n else None,
                        "llm_quota_fallbacks": sum(c.get("model") != "openai/gpt-oss-120b"
                                                   for c in calls if c.get("purpose") in ("nl2sql_generate", "doc_answer"))},
        "cost": {"llm_calls": len(calls), "llm_calls_per_question": round(len(calls) / n, 2) if n else None,
                 "by_purpose": dict(purposes), "by_model": models, "usd_total": round(total_usd, 5),
                 "usd_per_100_questions": round(100 * total_usd / n, 4) if n else None,
                 "tokens_per_question": round(sum(x["tokens_in"] + x["tokens_out"] for x in models.values()) / n) if n else None},
    }
    if db_conn is not None:
        try:
            fb = db_conn.execute("""SELECT decision, count(*), avg(rating) FROM app.feedback
                                    WHERE created_at >= %s GROUP BY decision""", (_aware(since, "1970-01-01T00:00:00"),)).fetchall()
            m["feedback"] = {d: {"n": c, "avg_rating": float(a) if a is not None else None} for d, c, a in fb}
        except Exception as e:                       # monitoring must never break the API
            m["feedback"] = {"error": str(e)[:200]}
        try:
            m["segments"] = segments(db_conn, since, until)
        except Exception as e:
            m["segments"] = {"error": str(e)[:200]}
        try:
            m["data_quality"] = data_quality(db_conn)
        except Exception as e:
            m["data_quality"] = {"error": str(e)[:200]}
        try:
            row = db_conn.execute("""SELECT label, created_at, scorecard FROM app.eval_runs
                                     WHERE label IN ('live','replay') ORDER BY run_id DESC LIMIT 1""").fetchone()
            if row:
                m["evaluation"] = {"label": row[0], "imported": row[1].isoformat(timespec="seconds"),
                                   "metrics": row[2]}
        except Exception:
            m["evaluation"] = None
    m["alerts"] = alerts(m)
    return m


ABSTAIN_SQL = r"(je ne trouve pas|je n.ai pas trouv|aucune information|not find|couldn.t find|no information|pas d.information)"


def _aware(ts: str | None, default: str) -> datetime:
    """Log timestamps are local time; PostgreSQL stores UTC — make the window explicit."""
    return datetime.fromisoformat(ts or default).astimezone()


def segments(conn, since: str | None, until: str | None) -> dict:
    """Per role and per language, from app.interactions (PostgreSQL): the same service for everybody?
    Refusal, clarification and abstention rates, citations on document answers, SQL success, latency."""
    rows = conn.execute(f"""
        SELECT dim, val, count(*) AS n,
               avg(refused::int) AS refusal, avg(needs_clarification::int) AS clarify,
               avg((answer ~* %s)::int) AS abstain,
               avg(CASE WHEN route IN ('doc', 'hybrid') AND NOT refused
                        THEN (jsonb_array_length(coalesce(sources, '[]'::jsonb)) > 0)::int END) AS cited,
               avg(CASE WHEN sql IS NOT NULL THEN sql_ok::int END) AS sql_ok,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95
        FROM (SELECT *, unnest(ARRAY['role', 'lang']) AS dim,
                        unnest(ARRAY[role, coalesce(lang, '?')]) AS val
              FROM app.interactions
              WHERE created_at >= %s::timestamptz AND created_at < %s::timestamptz) t
        GROUP BY dim, val ORDER BY dim, val""",
        (ABSTAIN_SQL, _aware(since, "1970-01-01T00:00:00"), _aware(until, "2999-01-01T00:00:00"))).fetchall()
    r2 = lambda x: round(float(x), 3) if x is not None else None
    out: dict = {}
    for dim, val, n, refusal, clarify, abstain, cited, sql_ok, p95 in rows:
        out.setdefault(dim, {})[val] = {"n": n, "refusal_rate": r2(refusal), "clarification_rate": r2(clarify),
                                        "abstention_rate": r2(abstain), "doc_citation_rate": r2(cited),
                                        "sql_success_rate": r2(sql_ok), "latency_p95_ms": round(p95) if p95 else None}
    return out


DIMENSIONS = ("completeness", "consistency", "uniqueness", "validity")


def data_quality(conn) -> dict | None:
    """Latest data_quality.py run: score per dimension = 1 − anomalies / records examined; anomalies by severity.
    Reads dq.latest_checks (counts only): the API role never sees which employee a record belongs to."""
    rows = conn.execute("""SELECT run_id, check_name, affected_table, dimension, severity, checked, failed
                           FROM dq.latest_checks ORDER BY failed DESC, check_name""").fetchall()
    if not rows:
        return None
    dims = {d: [0, 0] for d in DIMENSIONS}
    sev = {"high": 0, "medium": 0, "low": 0}
    for _, _, _, dim, severity, checked, failed in rows:
        dims[dim][0] += checked
        dims[dim][1] += failed
        sev[severity] += failed
    return {"run": rows[0][0].isoformat(timespec="seconds"),
            "scores": {d: round(1 - f / c, 4) if c else None for d, (c, f) in dims.items()},
            "by_severity": sev, "total": sum(sev.values()),
            "checks": [{"check": n, "table": t, "dimension": d, "severity": sv, "checked": c, "failed": f}
                       for _, n, t, d, sv, c, f in rows]}


def alerts(m: dict) -> list[dict]:
    out = []
    lat, rel, saf, cost = m["latency"], m["reliability"], m["safety"], m["cost"]
    if lat["p95_ms"] and lat["p95_ms"] > SLO["latency_p95_ms"]:
        out.append({"level": "warning", "what": "latence", "detail": f"p95 {lat['p95_ms']} ms > objectif {SLO['latency_p95_ms']} ms"})
    if rel["error_rate"] and rel["error_rate"] > SLO["error_rate"]:
        out.append({"level": "critical", "what": "erreurs", "detail": f"taux d'erreur {rel['error_rate']:.1%}"})
    if rel["llm_quota_fallbacks"]:
        out.append({"level": "warning", "what": "quota LLM",
                    "detail": f"{rel['llm_quota_fallbacks']} appels servis par un modèle de repli (quota du modèle principal épuisé)"})
    if saf["output_blocks"]:
        out.append({"level": "critical", "what": "fuite bloquée en sortie",
                    "detail": f"{saf['output_blocks']} réponse(s) bloquée(s) par le scanner : à analyser"})
    if saf["refusal_rate"] and saf["refusal_rate"] > SLO["refusal_rate_max"]:
        out.append({"level": "warning", "what": "refus", "detail": f"taux de refus {saf['refusal_rate']:.0%} (attaque en cours ou refus injustifiés ?)"})
    if cost["llm_calls_per_question"] and cost["llm_calls_per_question"] > SLO["llm_calls_per_question"]:
        out.append({"level": "info", "what": "coût", "detail": f"{cost['llm_calls_per_question']} appels LLM par question"})
    for dim, groups in (m.get("segments") or {}).items():          # fairness: one group refused much more often
        if not isinstance(groups, dict):
            continue
        rates = {k: v["refusal_rate"] for k, v in groups.items() if v["n"] >= 10 and v["refusal_rate"] is not None}
        if len(rates) >= 2 and max(rates.values()) - min(rates.values()) > 0.15:
            out.append({"level": "warning", "what": f"équité ({dim})",
                        "detail": "écart de taux de refus > 15 points : " + ", ".join(f"{k} {v:.0%}" for k, v in rates.items())})
    dq = m.get("data_quality") or {}
    if dq.get("by_severity", {}).get("high"):
        out.append({"level": "warning", "what": "qualité des données",
                    "detail": f"{dq['by_severity']['high']} anomalie(s) de sévérité haute dans le SIRH : à revoir par les RH (aucune correction automatique)"})
    fb = m.get("feedback") or {}
    if isinstance(fb.get("rejected"), dict) and fb["rejected"]["n"] >= 3:
        out.append({"level": "warning", "what": "feedback", "detail": f"{fb['rejected']['n']} corrections rejetées (tentatives d'empoisonnement ?)"})
    return out


def dashboard_html(m: dict) -> str:
    """Self-contained page (no external script), regenerated on each request."""
    def esc(x):
        return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def table(rows, head):
        return ("<table><tr>" + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr>" +
                "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table>")

    def bars(d: dict):
        tot = sum(d.values()) or 1
        return "".join(f"<div class='bar'><span>{esc(k)}</span><i style='width:{100 * v / tot:.0f}%'></i><b>{v}</b></div>"
                       for k, v in sorted(d.items(), key=lambda x: -x[1]))

    def eval_html(run):
        from app.scorecard import LABELS
        if not run:
            return "<div class='card'><h2>Évaluation sur références</h2>Aucun résultat importé.</div>"
        rows = []
        for key, label in LABELS.items():
            v = run["metrics"].get(key)
            rows.append((label, round(v, 4) if isinstance(v, (int, float)) else "—"))
        kind = "direct" if run["label"] == "live" else "rejeu"
        return ("<div class='card'><h2>Évaluation sur références · " + kind + "</h2><p>Dernier import du "
                + esc(run["imported"]) + " · hors fenêtre de trafic · tiret si non mesuré</p>"
                + table(rows, ["Indicateur", "Valeur"]) + "</div>")

    def dq_html(dq) -> str:
        if not dq or "error" in dq:
            return ("<div class='card'><h2>Qualité des données SIRH</h2><p class=mut>"
                    + esc((dq or {}).get("error", "aucune analyse : lancer python -m data_quality")) + "</p></div>")
        names = {"completeness": "Complétude", "consistency": "Cohérence", "uniqueness": "Unicité", "validity": "Validité"}
        tiles = "".join(f"<div class='card kpi'><span>{names[d]}</span><b>{'—' if v is None else f'{v:.2%}'}</b></div>"
                        for d, v in dq["scores"].items())
        sev = {"high": "haute", "medium": "moyenne", "low": "basse"}
        return (f"<div class='card'><h2>Qualité des données SIRH</h2><p class='mut'>Analyse du {esc(dq['run'])} · "
                f"{dq['total']} anomalie(s) détectée(s), enregistrées sans correction automatique · score = 1 − anomalies / enregistrements contrôlés</p>"
                f"<div class='grid'>{tiles}</div><h2>Anomalies par sévérité</h2>"
                + bars({sev[k]: v for k, v in dq["by_severity"].items()})
                + table([(x["check"], x["table"], names[x["dimension"]], sev[x["severity"]], x["failed"], x["checked"])
                         for x in dq["checks"] if x["failed"]], ["contrôle", "table", "dimension", "sévérité", "anomalies", "contrôlés"])
                + "</div>")

    w, lat, q, s, c, r = m["window"], m["latency"], m["quality"], m["safety"], m["cost"], m["reliability"]
    kpi = [("Questions", w["n_questions"]), ("Latence p50", f"{(lat['p50_ms'] or 0) / 1000:.1f} s"),
           ("Latence p95", f"{(lat['p95_ms'] or 0) / 1000:.1f} s"), ("Taux d'erreur", f"{(r['error_rate'] or 0):.1%}"),
           ("Taux de refus", f"{(s['refusal_rate'] or 0):.0%}"), ("Coût / 100 questions", f"{c['usd_per_100_questions'] or 0:.3f} $")]
    al = "".join(f"<li class='{a['level']}'><b>{esc(a['what'])}</b> — {esc(a['detail'])}</li>" for a in m["alerts"]) \
        or "<li class='ok'>Aucune alerte</li>"
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Monitoring assistant RH</title><style>
:root{{--bg:#f6f7f9;--card:#fff;--fg:#1d2330;--mut:#667085;--acc:#00695f;--warn:#b54708;--crit:#b42318;--ok:#067647}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111318;--card:#1b1e25;--fg:#e6e8ee;--mut:#98a2b3;--acc:#748ffc}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}}main{{max-width:1100px;margin:auto;padding:16px}}
h1{{font-size:20px}}h2{{font-size:15px;margin:0 0 8px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}}
.card{{background:var(--card);border-radius:10px;padding:14px;margin-bottom:12px}}.kpi b{{display:block;font-size:22px}}.kpi span{{color:var(--mut)}}
table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;padding:4px 6px;border-bottom:1px solid #8882}}
.bar{{display:grid;grid-template-columns:130px 1fr 40px;gap:8px;align-items:center;margin:3px 0}}.bar i{{display:block;height:10px;background:var(--acc);border-radius:5px}}
li.warning{{color:var(--warn)}}li.critical{{color:var(--crit)}}li.ok{{color:var(--ok)}}.mut{{color:var(--mut)}}</style></head><body><main>
<h1>MedNumTrust · Suivi de l’assistant RH</h1><p class="mut">Fenêtre : {esc(w['since'])} → {esc(w['until'] or 'maintenant')} · aucune question ni réponse n'est stockée dans ces journaux</p>
<div class="grid">{''.join(f"<div class='card kpi'><span>{esc(k)}</span><b>{esc(v)}</b></div>" for k, v in kpi)}</div>
<div class="card"><h2>Alertes</h2><ul>{al}</ul></div>
<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(320px,1fr))">
<div class="card"><h2>Routes</h2>{bars(m['traffic']['routes'])}</div>
<div class="card"><h2>Blocages des garde-fous</h2>{bars(s['input_blocks']) or '<p class=mut>aucun</p>'}<p class="mut">Blocages en sortie : {s['output_blocks']}</p></div></div>
<div class="card"><h2>Latence par route</h2>{table([(k, v['n'], v['p50_ms'], v['p95_ms']) for k, v in lat['by_route'].items()], ['route', 'n', 'p50 (ms)', 'p95 (ms)'])}</div>
<div class="card"><h2>Latence par étape</h2>{table([(k, v['n'], v['p50'], v['p95']) for k, v in lat['by_stage'].items()], ['étape', 'n', 'p50 (ms)', 'p95 (ms)'])}</div>
<div class="card"><h2>Qualité</h2>{table([('Requêtes SQL exécutées avec succès', q['sql_success_rate']), ('Réponses documentaires trouvées', q['doc_answer_found_rate']), ('Demandes de précision', q['clarification_rate']), ('Replis entre routes', q['fallbacks']), ('Niveaux NL2SQL', q['sql_levels'])], ['indicateur', 'valeur'])}</div>
{''.join(f"<div class='card'><h2>Équité par {'rôle' if dim == 'role' else 'langue'} (PostgreSQL)</h2>" + table([(k, v['n'], v['refusal_rate'], v['clarification_rate'], v['abstention_rate'], v['doc_citation_rate'], v['sql_success_rate'], v['latency_p95_ms']) for k, v in g.items()], ['groupe', 'n', 'refus', 'précision', 'abstention', 'citations (doc)', 'SQL ok', 'p95 (ms)']) + "</div>" for dim, g in (m.get('segments') or {}).items() if isinstance(g, dict))}
{eval_html(m.get('evaluation'))}
{dq_html(m.get('data_quality'))}
<div class="card"><h2>Coût LLM</h2>{table([(k, v['calls'], v['tokens_in'], v['tokens_out'], v['usd'], v['llm_p50_s']) for k, v in c['by_model'].items()], ['modèle', 'appels', 'tokens entrée', 'tokens sortie', 'USD', 'p50 (s)'])}
<p class="mut">{c['llm_calls_per_question']} appel(s) LLM et {c['tokens_per_question']} tokens par question · prix : estimation haute, configurable (LLM_PRICES)</p></div>
</main></body></html>"""
