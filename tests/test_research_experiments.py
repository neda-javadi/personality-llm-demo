import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from personality_llm.schema import TRAITS
from personality_llm.text import normalize
from personality_llm.training import research_experiments as research
from personality_llm.training.labels import partition


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class PilotBenchmarkTests(unittest.TestCase):
    def test_pilot_uses_same_holdout_for_all_candidates_and_excludes_pseudo_overlap(self):
        ids = [str(i) for i in range(200)]
        test_ids = [key for key in ids if partition(key) == "test_reserved"][:5]
        dev_ids = [key for key in ids if partition(key) != "test_reserved"][:12]
        rows = [{"participant_id": key, "questionnaire_id": "test-version",
                 "text": f"متن کاملاً مصنوعی برای آزمون شماره {key}",
                 **dict.fromkeys(TRAITS, 0.4 if int(key) % 2 else 0.6)}
                for key in dev_ids + test_ids]
        holdout = {row["text"] for row in rows if row["participant_id"] in test_ids}
        valid_pseudo = "این متن مصنوعی فقط برای آموزش نیمه‌نظارتی است"
        pseudo = [{"text": text, "confidence": confidence, **dict.fromkeys(TRAITS, 0.5)}
                  for text, confidence in [(valid_pseudo, 0.9), (rows[-1]["text"], 0.95),
                                           ("این متن مصنوعی کفایت شواهد ندارد", 0.4)]]

        class Dummy:
            def predict(self, x):
                return np.full((len(x), len(TRAITS)), 0.5)

        def fit_candidate(name, train, train_y, val, val_y, extra, **kwargs):
            self.assertTrue(holdout.isdisjoint(train + val))
            self.assertEqual(set(extra), {normalize(valid_pseudo)})
            return {"features": features, "regressor": Dummy()}, research.metric_report(val_y, Dummy().predict(val))

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            labeled, pseudo_csv = folder / "labeled.csv", folder / "pseudo.csv"
            output = folder / "reports"
            write_csv(labeled, ["participant_id", "questionnaire_id", "text", *TRAITS], rows)
            write_csv(pseudo_csv, ["text", "confidence", *TRAITS], pseudo)
            with patch.object(research, "FrozenFeatures") as factory, patch.object(
                    research, "fit_candidate", side_effect=fit_candidate):
                features = factory.return_value
                features.transform.side_effect = lambda texts: np.ones((len(texts), 1))
                report = research.run(labeled, output, pseudo_path=pseudo_csv, encoder="fake",
                                      seeds=2, benchmark_pilot=True)

            self.assertEqual(report["held_out_counts"]["test"], 5)
            self.assertEqual(report["holdout_status"], "internal_pilot_not_independent")
            self.assertEqual(report["pseudo_policy"]["excluded_exact_overlap"], 1)
            self.assertEqual(report["pseudo_count"], 1)
            self.assertEqual(set(report["held_out"]) - {"constant_mean_baseline"}, set(report["validation"]))
            self.assertIn("pseudo_effect_on_parsbert_mlp", report["ablations"])
            self.assertEqual({path.name for path in output.iterdir()}, {"pilot_benchmark.json", "pilot_benchmark.md"})

    def test_pilot_cannot_generate_a_final_model(self):
        with self.assertRaisesRegex(ValueError, "cannot generate or deploy a final model"):
            research.run(None, None, final=True, benchmark_pilot=True)
