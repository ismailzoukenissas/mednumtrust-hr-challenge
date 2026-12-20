"""Offline contract and retrieval tests. No provider, embeddings or HRIS needed."""
import sys
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import answer, grounding, privacy, router
from nl2sql import retrieve
from nl2sql.pipeline import salary_view


class Review(unittest.TestCase):
    def test_limit(self):
        from nl2sql.validate import validate
        base = "SELECT employee_id FROM employees"
        self.assertTrue(validate(base).sql.endswith("LIMIT 200"))
        self.assertTrue(validate(base + " LIMIT 5").sql.endswith("LIMIT 5"))
        self.assertTrue(validate(base + " LIMIT 500").sql.endswith("LIMIT 200"))
        self.assertFalse(validate(base + " LIMIT NULL").ok)

    def test_claims(self):
        for s in ("Le budget est illimité", "There is no monthly cap", "Sans plafond"):
            self.assertFalse(grounding.ground(s, [1], ["Le plafond est de 56 euros."]).supported)
        self.assertTrue(grounding.ground("Unlimited", [1], ["Allocation illimitée"]).supported)
        self.assertFalse(grounding.ground("56", [], []).supported)

    def test_sources(self):
        hits = [SimpleNamespace(source_id="A.pdf", locator=f"p.{i}", chunk_id=i,
                                content=f"Budget de {i} euros", score=10) for i in (1, 2)]
        with patch.object(answer.llm, "chat_json", return_value=({"answer": "Budget de 2 euros [2]. "
                          "Budget de 1 euro.", "citations": [2, 1]}, None)):
            result = answer.doc_answer("Budget ?", hits, {}, "fr")
        self.assertEqual([h["locator"] for h in result.sources], ["p.2", "p.1"])
        self.assertTrue(result.sources[0]["snippet"])
        self.assertIn("[1]", result.answer)
        self.assertIn("[2]", result.answer)

    def test_scope(self):
        for q in ("my team", "mon équipe", "mes directs sans les indirects"):
            self.assertEqual(salary_view(q), "team_salary_stats")
        for q in ("toute ma hiérarchie", "my entire hierarchy"):
            self.assertEqual(salary_view(q), "hierarchy_salary_stats")

    def test_profile(self):
        for route in ("doc", "hybrid", "sql"):
            with patch.object(router.llm, "chat_json", return_value=({"route": route}, None)):
                self.assertEqual(router.route("How can I report harassment?", [])[0].personal, route == "hybrid")
        self.assertFalse(router.route_by_scores("How do I report harassment?", 0, 3).personal)
        history = privacy.history_for_llm([dict(original="private", route="sql", answer="private",
                                                question="test +216 00 000 000")])
        self.assertNotIn("private", str(history))
        self.assertNotIn("216", str(history))

    def test_progression(self):
        kb = retrieve.KnowledgeBase.__new__(retrieve.KnowledgeBase)
        kb.profile = "datrics_strict"
        kb.params = dict(retrieve.DEFAULT_PARAMS, ex_rerank=True)
        kb.thresholds = dict(fewshot_p95_inter=.6, reuse_p99_inter=.8, intra_p01=.5)
        kb.examples = {i: dict(question=str(i), min_role="hr_admin" if i == 3 else "employee",
                               data_sources={}) for i in (1, 2, 3)}
        kb.ex_ids = [1, 1, 1, 2, 3]
        kb.ex_kinds = ["normalized", "normalized_main", "question", "question", "normalized"]
        kb.tables = {"employees": {}, "sites": {}}
        kb.td_names, kb.td_kinds, kb.td_vecs = ["employees"], ["name"], np.ones((1, 1))
        kb.rules = [dict(rule_id="R0", keywords=["effectif"], tables=["sites"])]
        kb.glossary, kb.entity_map, kb.graph = [], [("effectif", "major", "employees", 1)], {}
        for n, m, x, stage, level in [(.61, .9, .7, "N", "L1"), (.55, .81, .7, "N+M", "L1"),
                                      (.1, .2, .7, "expanded", "L2"), (.1, .2, .35, "expanded", "L3")]:
            kb.ex_vecs = np.array([[n], [m], [x], [x - .1], [1.]])
            with patch.object(retrieve.embedder, "embed", side_effect=lambda texts, **kw: np.ones((len(texts), 1))), \
                    patch.object(retrieve.embedder, "rerank_scores", return_value=[1., 2.]) as ce:
                r = kb.retrieve("effectif par site en 2026", np.ones(1))
                self.assertEqual((r.stage, r.level), (stage, level))
                self.assertIn("sites", r.tables)
                self.assertNotIn(3, [i for i, _ in r.candidates])
                self.assertEqual(ce.called, level == "L2")
                if level == "L2":
                    self.assertEqual(r.examples[0]["question"], "2")


if __name__ == "__main__":
    unittest.main()
