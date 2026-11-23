"""Reliability statistics and reverse-item scoring."""

import unittest
from pathlib import Path

import numpy as np

from personality_llm.core import TRAITS
from personality_llm.evaluation import reliability
from personality_llm.survey import store

ROOT = Path(__file__).resolve().parents[1]


def _simulated_answers(items, count, seed=0, noise=0.6):
    rng = np.random.default_rng(seed)
    latent = {trait: rng.normal(size=count) for trait in TRAITS}
    rows = []
    for person in range(count):
        answers = {}
        for item in items:
            raw = latent[item["trait"]][person] * (-1 if item["reverse"] else 1)
            answers[str(item["id"])] = int(np.clip(round(3 + raw + rng.normal(0, noise)), 1, 5))
        rows.append(answers)
    return rows


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.items = store.inventory()["items"]

    def test_alpha_matches_known_value(self):
        matrix = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 5]], float)
        self.assertAlmostEqual(reliability.cronbach_alpha(matrix), 1.5 * (1 - 4.25 / 12.25), places=3)
        self.assertIsNone(reliability.cronbach_alpha(np.ones((4, 3))))

    def test_reverse_items_are_flipped_before_computing_reliability(self):
        rows = _simulated_answers(self.items, 300)
        report = reliability.reliability(rows, self.items)
        for trait in TRAITS:
            self.assertGreater(report["per_trait"][trait]["alpha"], 0.7)
            self.assertGreater(report["per_trait"][trait]["omega"], 0.7)
        unflipped = [{**row, **{str(item["id"]): 6 - row[str(item["id"])]
                                for item in self.items if item["reverse"]}} for row in rows]
        broken = reliability.reliability(unflipped, self.items)
        self.assertLess(broken["mean"]["alpha"], report["mean"]["alpha"])

    def test_small_sample_carries_a_warning(self):
        report = reliability.reliability(_simulated_answers(self.items, 16), self.items)
        self.assertIn("warning", report)
        self.assertEqual(report["n"], 16)

    def test_alpha_interval_brackets_the_point_estimate(self):
        rows = _simulated_answers(self.items, 120)
        report = reliability.reliability(rows, self.items)
        for trait in TRAITS:
            alpha = report["per_trait"][trait]["alpha"]
            lower, upper = report["per_trait"][trait]["alpha_ci"]
            self.assertLessEqual(lower, alpha)
            self.assertGreaterEqual(upper, alpha)
            self.assertLess(lower, upper)
        self.assertIsNotNone(report["mean"]["alpha_ci"])

    def test_alpha_interval_is_reproducible(self):
        rows = _simulated_answers(self.items, 40)
        first = reliability.reliability(rows, self.items)
        second = reliability.reliability(rows, self.items)
        self.assertEqual(first["per_trait"], second["per_trait"])

    def test_pilot_export_reliability_runs_when_available(self):
        source = ROOT / "data/raw/survey_export/Export_pilot.xlsx"
        if not source.is_file():
            self.skipTest("pilot export not available")
        rows = reliability.answers_from_export(source)
        report = reliability.reliability(rows, self.items)
        self.assertEqual(report["n"], len(rows))
        self.assertIn("warning", report)


class ReverseScoringTests(unittest.TestCase):
    def test_reverse_item_is_scored_inverted(self):
        questionnaire = store.inventory()
        base = {str(item["id"]): 3 for item in questionnaire["items"]}
        reverse_item = next(item for item in questionnaire["items"] if item["reverse"])
        forward_item = next(item for item in questionnaire["items"]
                            if not item["reverse"] and item["trait"] == reverse_item["trait"])
        low = store.score_answers({**base, str(reverse_item["id"]): 1}, questionnaire)
        high = store.score_answers({**base, str(reverse_item["id"]): 5}, questionnaire)
        self.assertGreater(low[reverse_item["trait"]], high[reverse_item["trait"]])
        forward_high = store.score_answers({**base, str(forward_item["id"]): 5}, questionnaire)
        self.assertEqual(forward_high[forward_item["trait"]], low[reverse_item["trait"]])

    def test_all_extreme_answers_map_to_zero_and_one(self):
        questionnaire = store.inventory()
        top = {str(item["id"]): 1 if item["reverse"] else 5 for item in questionnaire["items"]}
        bottom = {str(item["id"]): 5 if item["reverse"] else 1 for item in questionnaire["items"]}
        self.assertTrue(all(value == 1 for value in store.score_answers(top, questionnaire).values()))
        self.assertTrue(all(value == 0 for value in store.score_answers(bottom, questionnaire).values()))


if __name__ == "__main__":
    unittest.main()
