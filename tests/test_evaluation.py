"""Metrics, questionnaire/Code.gs consistency, xlsx import and method comparison."""

import csv
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from personality_llm.core import TRAITS
from personality_llm.evaluation import compare_methods
from personality_llm.evaluation.metrics import (constant_baseline, correlation, evaluate,
                                                diagnose, holm_adjust, leave_one_out_baseline,
                                                leave_one_out_predictions, permutation_p_value,
                                                skill_score, skill_uncertainty, standardized_mae,
                                                to_binary, uncertainty)
from personality_llm.privacy import redact_contacts
from personality_llm.survey import store, sync_inventory
from personality_llm.training import import_survey_export

ROOT = Path(__file__).resolve().parents[1]


class MetricsTests(unittest.TestCase):
    def test_perfect_prediction(self):
        truth = np.random.default_rng(0).random((20, 5))
        report = evaluate(truth, truth)
        self.assertEqual(report["mean"]["mae"], 0)
        self.assertEqual(report["mean"]["pearson"], 1)
        self.assertEqual(report["mean"]["f1_macro"], 1)

    def test_binary_threshold_is_inclusive(self):
        self.assertEqual(to_binary([0.49, 0.5, 0.51]).tolist(), [0, 1, 1])

    def test_correlation_is_undefined_for_constant_or_tiny_samples(self):
        self.assertTrue(np.isnan(correlation([1, 1, 1, 1], [1, 2, 3, 4])))
        self.assertTrue(np.isnan(correlation([1, 2], [1, 2])))

    def test_leave_one_out_mean_excludes_the_person_predicted(self):
        truth = np.array([[0.2] * 5, [0.4] * 5, [0.9] * 5])
        predicted = leave_one_out_predictions(truth)
        self.assertAlmostEqual(predicted[0, 0], 0.65)
        self.assertAlmostEqual(predicted[2, 0], 0.3)
        report = leave_one_out_baseline(truth)
        self.assertIsNone(report["mean"]["pearson"])

    def test_holm_adjustment_is_monotone_and_skips_none(self):
        adjusted = holm_adjust([0.01, None, 0.04, 0.03])
        self.assertEqual(adjusted, [0.03, None, 0.06, 0.06])

    def test_uncertainty_intervals_contain_the_estimate_and_are_reproducible(self):
        rng = np.random.default_rng(1)
        truth = rng.random((16, 5))
        predicted = np.clip(truth + rng.normal(0, 0.1, truth.shape), 0, 1)
        first = uncertainty(truth, predicted, n_boot=300)
        second = uncertainty(truth, predicted, n_boot=300)
        self.assertEqual(first, second)
        point = evaluate(truth, predicted)["per_trait"]["openness"]["mae"]
        low, high = first["per_trait"]["openness"]["mae_ci"]
        self.assertLessEqual(low, point)
        self.assertGreaterEqual(high, point)
        self.assertLess(first["per_trait"]["openness"]["pearson_p"], 0.05)

    def test_permutation_p_value_is_one_sided_and_reproducible(self):
        rng = np.random.default_rng(5)
        truth = rng.random(16)
        informative = truth + rng.normal(0, 0.05, 16)
        self.assertLess(permutation_p_value(truth, informative, n_perm=2000), 0.01)
        self.assertEqual(permutation_p_value(truth, informative, n_perm=500),
                         permutation_p_value(truth, informative, n_perm=500))
        self.assertGreater(permutation_p_value(truth, -truth, n_perm=2000), 0.9)
        self.assertTrue(np.isnan(permutation_p_value(truth, np.ones(16))))

    def test_leave_one_out_mean_is_flagged_as_artificial_anticorrelation(self):
        truth = np.random.default_rng(2).random((16, 5))
        baseline = leave_one_out_predictions(truth)
        skill = skill_score(truth, baseline, baseline)
        self.assertEqual(skill["mean"], 0)
        baseline_mae = evaluate(truth, baseline)["mean"]["mae"]
        self.assertEqual(diagnose(-1.0, baseline_mae, baseline_mae, 0), "artificial_anticorrelation")
        self.assertEqual(diagnose(0.4, 0.1, baseline_mae, 0.3), "above_baseline")
        self.assertEqual(diagnose(0.1, 0.4, baseline_mae, -0.2), "no_information")

    def test_flat_predictions_report_no_ranking_correlation(self):
        truth = np.random.default_rng(2).random((16, 5))
        baseline = leave_one_out_predictions(truth)
        near_mean = baseline + np.random.default_rng(3).normal(0, 0.005, baseline.shape)
        report = evaluate(truth, near_mean)
        self.assertIsNone(report["mean"]["pearson"])
        self.assertIsNone(report["mean"]["spearman"])
        self.assertFalse(any(row["rankable"] for row in report["per_trait"].values()))
        self.assertEqual(diagnose(report["mean"]["pearson"], report["mean"]["mae"],
                                  evaluate(truth, baseline)["mean"]["mae"],
                                  skill_score(truth, near_mean, baseline)["mean"]),
                         "no_information")

    def test_skill_score_is_one_for_perfect_prediction(self):
        truth = np.random.default_rng(4).random((12, 5))
        skill = skill_score(truth, truth, np.full_like(truth, 0.5))
        self.assertEqual(skill["mean"], 1)

    def test_skill_interval_is_positive_only_for_a_real_gain(self):
        rng = np.random.default_rng(8)
        truth = rng.random((24, 5))
        baseline = leave_one_out_predictions(truth)
        informative = np.clip(truth + rng.normal(0, 0.08, truth.shape), 0, 1)
        gain = skill_uncertainty(truth, informative, baseline, n_boot=300, n_perm=500)
        self.assertGreater(gain["mean"]["skill_ci"][0], 0)
        self.assertTrue(gain["mean"]["rankable"])
        useless = skill_uncertainty(truth, baseline, baseline, n_boot=300, n_perm=500)
        self.assertLessEqual(useless["mean"]["skill_ci"][0], 0)
        self.assertAlmostEqual(useless["mean"]["skill_perm_p"], 1.0, places=2)

    def test_skill_uncertainty_is_reproducible(self):
        rng = np.random.default_rng(9)
        truth = rng.random((16, 5))
        baseline = leave_one_out_predictions(truth)
        predicted = np.clip(truth * 0.5 + 0.25, 0, 1)
        first = skill_uncertainty(truth, predicted, baseline, n_boot=200, n_perm=200)
        second = skill_uncertainty(truth, predicted, baseline, n_boot=200, n_perm=200)
        self.assertEqual(first, second)

    def test_standardized_mae_ignores_scale_and_offset(self):
        truth = np.random.default_rng(6).random(20)
        self.assertAlmostEqual(standardized_mae(truth, truth * 0.3 + 0.1), 0, places=9)
        self.assertTrue(np.isnan(standardized_mae(truth, np.ones(20))))

    def test_scatter_label_hides_correlation_of_a_flat_prediction(self):
        """The chart must gate like the report, not print r for a constant output."""
        from personality_llm.evaluation.plots import trait_label

        truth = np.random.default_rng(7).random(30)
        self.assertIn("no signal", trait_label(truth, np.full(30, truth.mean())))
        self.assertTrue(trait_label(truth, truth * 0.8 + 0.1).startswith("r="))


class PrivacyTests(unittest.TestCase):
    def test_contact_details_are_redacted(self):
        text = "ایمیل من test.user@example.com و سایت https://example.org/x و تلفن 09123456789 است"
        cleaned = redact_contacts(text)
        for secret in ("test.user@example.com", "https://example.org", "09123456789"):
            self.assertNotIn(secret, cleaned)
        self.assertEqual(redact_contacts("متن ساده"), "متن ساده")

    def test_constant_baseline_has_no_correlation(self):
        train = np.full((10, 5), 0.4)
        truth = np.random.default_rng(1).random((12, 5))
        report = constant_baseline(train, truth)
        self.assertIsNone(report["mean"]["pearson"])
        self.assertGreater(report["mean"]["mae"], 0)

    def test_shape_is_validated(self):
        with self.assertRaises(ValueError):
            evaluate(np.zeros((3, 4)), np.zeros((3, 4)))


class InventoryConsistencyTests(unittest.TestCase):
    def test_inventory_matches_code_gs(self):
        source = (ROOT / "integrations/google_webapp/Code.gs").read_text(encoding="utf-8")
        generated = sync_inventory.build(source)
        saved = json.loads((ROOT / "personality_llm/survey/inventory.json").read_text(encoding="utf-8"))
        self.assertEqual(generated["items"], saved["items"])
        self.assertEqual(generated["id"], saved["id"])

    def test_every_trait_has_five_reverse_items(self):
        items = store.inventory()["items"]
        for trait in TRAITS:
            group = [item for item in items if item["trait"] == trait]
            self.assertEqual(len(group), 10)
            self.assertEqual(sum(item["reverse"] for item in group), 5)

    def test_inventory_is_not_self_approved(self):
        self.assertFalse(store.inventory()["approved"])


class XlsxImportTests(unittest.TestCase):
    def test_column_letters(self):
        self.assertEqual(import_survey_export._column_index("A1"), 0)
        self.assertEqual(import_survey_export._column_index("AA7"), 26)

    def test_pilot_export_is_consistent(self):
        source = ROOT / "data/raw/survey_export/Export_pilot.xlsx"
        if not source.is_file():
            self.skipTest("pilot export not available")
        with tempfile.TemporaryDirectory() as directory:
            report = import_survey_export.convert(source, Path(directory) / "labeled.csv")
        self.assertEqual(report["score_mismatches_with_sheet"], 0)
        self.assertEqual(report["written"], report["source_rows"])
        self.assertEqual(report["pilot"], report["written"] < import_survey_export.MIN_PARTICIPANTS)


def _write_labeled(path, count):
    rng = np.random.default_rng(3)
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["participant_id", "text", *TRAITS, "questionnaire_id"])
        for index in range(count):
            writer.writerow([f"p{index:03d}", f"متن شمارهٔ {index} برای آزمون مقایسهٔ روش‌ها",
                             *[round(float(value), 3) for value in rng.random(5)], "test_v1"])


class ConstantStub:
    def predict(self, texts):
        return [[0.3] * 5 for _ in texts]


class CompareMethodsTests(unittest.TestCase):
    def test_llm_repeats_are_averaged_cached_and_reported(self):
        calls = []

        def noisy(text):
            calls.append(text)
            value = 0.2 if len(calls) % 2 else 0.4
            return {trait: value for trait in TRAITS}

        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 5)
            args = dict(cache_path=Path(directory) / "c.json", model_path=Path(directory) / "none.joblib",
                        output=Path(directory) / "out", analyze=noisy, trained_cv=False, repeats=2)
            first = compare_methods.run(labeled, **args)
            second = compare_methods.run(labeled, **args)
        self.assertEqual(first["llm_status"]["new_calls"], 10)
        self.assertEqual(second["llm_status"]["new_calls"], 0)
        self.assertEqual(len(calls), 10)
        self.assertGreater(first["llm_status"]["mean_sd_across_repeats"]["openness"], 0)
        self.assertIn("skill_vs_baseline", first)
        self.assertIn("llm", first["diagnosis"])

    def test_markdown_drops_fixed_threshold_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 8)
            compare_methods.run(labeled, cache_path=Path(directory) / "c.json",
                                model_path=Path(directory) / "none.joblib",
                                output=Path(directory) / "out", trained_cv=False,
                                analyze=lambda text: {trait: 0.4 for trait in TRAITS})
            markdown = (Path(directory) / "out/comparison.md").read_text(encoding="utf-8")
        self.assertNotIn("f1_macro", markdown)
        self.assertIn("z_mae", markdown)
        self.assertIn("skill", markdown)

    def test_markdown_labels_positive_pilot_intervals_as_exploratory(self):
        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 20)
            output = Path(directory) / "out"
            compare_methods.run(labeled, cache_path=Path(directory) / "c.json",
                                model_path=Path(directory) / "none.joblib",
                                output=output, trained_cv=False,
                                analyze=lambda text: {trait: 0.5 for trait in TRAITS})
            markdown = (output / "comparison.md").read_text(encoding="utf-8")
            report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
        self.assertIn("بازهٔ اکتشافی مهارت", markdown)
        self.assertNotIn("برتری اثبات‌شده", markdown)
        self.assertIn("اثر انتخاب", markdown)
        self.assertIn("skill_uncertainty", report)
        positive = [name for name, entry in report["skill_uncertainty"].items()
                    if (entry["mean"]["skill_ci"][0] or 0) > 0]
        if positive:
            self.assertIn(positive[0], markdown)
        else:
            self.assertIn("هیچ روشی", markdown)

    def test_offline_without_cache_or_model_reports_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 12)
            report = compare_methods.run(labeled, offline=True, cache_path=Path(directory) / "c.json",
                                         model_path=Path(directory) / "none.joblib",
                                         output=Path(directory) / "out", trained_cv=False)
            self.assertEqual(report["unavailable"], ["llm", "trained_model"])
            self.assertIn("constant_mean_baseline", report["methods"])
            self.assertTrue((Path(directory) / "out/comparison.md").is_file())

    def test_trained_model_falls_back_to_leave_one_out(self):
        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 6)
            report = compare_methods.run(labeled, offline=True, cache_path=Path(directory) / "c.json",
                                         model_path=Path(directory) / "none.joblib",
                                         output=Path(directory) / "out")
            self.assertEqual(report["trained_status"]["mode"], "leave_one_out_cv")
            self.assertNotIn("trained_model", report["unavailable"])

    def test_llm_scores_are_cached_and_never_store_text(self):
        calls = []

        def fake(text):
            calls.append(text)
            return {**{trait: 0.5 for trait in TRAITS}, "confidence": 0.9}

        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 8)
            cache = Path(directory) / "cache.json"
            args = dict(cache_path=cache, model_path=Path(directory) / "none.joblib",
                        output=Path(directory) / "out", analyze=fake)
            first = compare_methods.run(labeled, **args)
            second = compare_methods.run(labeled, **args)
            self.assertEqual(len(calls), 8)
            self.assertEqual(first["llm_status"]["new_calls"], 8)
            self.assertEqual(second["llm_status"]["new_calls"], 0)
            self.assertIn("llm", first["methods"])
            self.assertIsNone(re.search("متن شمارهٔ", cache.read_text(encoding="utf-8")))

    def test_failed_llm_calls_are_excluded_not_fatal(self):
        def failing(text):
            raise RuntimeError("network down")

        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 6)
            report = compare_methods.run(labeled, cache_path=Path(directory) / "c.json",
                                         model_path=Path(directory) / "none.joblib",
                                         output=Path(directory) / "out", analyze=failing)
            self.assertEqual(report["llm_status"]["failed_calls"], 6)
            self.assertIn("llm", report["unavailable"])

    def test_text_is_redacted_before_it_reaches_the_llm(self):
        seen = []

        def fake(text):
            seen.append(text)
            return {trait: 0.5 for trait in TRAITS}

        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            with labeled.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["participant_id", "text", *TRAITS, "questionnaire_id"])
                for index in range(4):
                    writer.writerow([f"p{index}", f"ایمیل a{index}@mail.com متن {index}",
                                     *[0.1 * (index + 1)] * 5, "test_v1"])
            compare_methods.run(labeled, cache_path=Path(directory) / "c.json",
                                model_path=Path(directory) / "none.joblib",
                                output=Path(directory) / "out", analyze=fake)
        self.assertEqual(len(seen), 4)
        self.assertTrue(all("@mail.com" not in text for text in seen))

    def test_report_uses_leave_one_out_baseline_and_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 10)
            report = compare_methods.run(labeled, cache_path=Path(directory) / "c.json",
                                         model_path=Path(directory) / "none.joblib",
                                         output=Path(directory) / "out",
                                         analyze=lambda text: {trait: 0.4 for trait in TRAITS})
            self.assertEqual(report["baseline_source"], "leave_one_out")
            self.assertIn("llm", report["uncertainty"])
            self.assertTrue(any("n=10" in note for note in report["notes"]))

    def test_split_all_never_scores_with_the_saved_model(self):
        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 10)
            saved = Path(directory) / "saved.joblib"
            saved.write_bytes(b"not a real model")
            report = compare_methods.run(labeled, cache_path=Path(directory) / "c.json",
                                         model_path=saved, output=Path(directory) / "out",
                                         analyze=lambda text: {trait: 0.4 for trait in TRAITS})
            self.assertEqual(report["trained_status"]["mode"], "leave_one_out_cv")
            self.assertIn("trained_model", report["methods"])

    def test_reserved_split_refits_instead_of_scoring_with_saved_model(self):
        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 60)
            saved = Path(directory) / "saved.joblib"
            saved.write_bytes(b"not a real model")
            rows, train, _, methods, (_, status, _) = compare_methods.scored_predictions(
                labeled, split="test_reserved", offline=True, cache_path=Path(directory) / "cache.json",
                model_path=saved)
            self.assertTrue(rows)
            self.assertEqual(status["mode"], "disjoint_fit")
            self.assertTrue({row.participant_id for row in rows}.isdisjoint(row.participant_id for row in train))
            self.assertEqual(set(methods["trained_model"]), {row.participant_id for row in rows})

    def test_single_shared_prediction_uses_other_respondents_for_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 8)
            rows, _, _ = compare_methods.load_reference(labeled)
            report = compare_methods.compare(rows, [], {"one": {rows[0].participant_id: rows[0].scores}})
            self.assertEqual(report["n_compared"], 1)
            self.assertEqual(report["baseline_source"], "leave_one_out")
            self.assertIn("constant_mean_baseline", report["methods"])

    def test_dataset_method_is_compared_with_translated_text(self):
        import joblib

        seen = []

        def translate(text):
            seen.append(text)
            return "english"

        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 8)
            model = Path(directory) / "english.joblib"
            joblib.dump(ConstantStub(), model)
            args = dict(cache_path=Path(directory) / "c.json", model_path=Path(directory) / "none.joblib",
                        output=Path(directory) / "out", analyze=lambda text: {trait: 0.4 for trait in TRAITS},
                        dataset_model_path=model, translate=translate)
            first = compare_methods.run(labeled, **args)
            second = compare_methods.run(labeled, **args)
        self.assertIn("dataset_model", first["methods"])
        self.assertEqual(first["dataset_status"]["new_calls"], 8)
        self.assertEqual(second["dataset_status"]["new_calls"], 0)
        self.assertEqual(len(seen), 8)

    def test_missing_dataset_model_is_reported_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            labeled = Path(directory) / "labeled.csv"
            _write_labeled(labeled, 6)
            report = compare_methods.run(labeled, offline=True, cache_path=Path(directory) / "c.json",
                                         model_path=Path(directory) / "none.joblib",
                                         output=Path(directory) / "out",
                                         dataset_model_path=Path(directory) / "missing.joblib")
        self.assertIn("dataset_model", report["unavailable"])


if __name__ == "__main__":
    unittest.main()
