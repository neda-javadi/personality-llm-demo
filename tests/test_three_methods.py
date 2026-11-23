import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from personality_llm import core
from personality_llm.core import TRAITS
from personality_llm.trust import COMPARISON_KEYS


class FakeModel:
    def __init__(self, value):
        self.value = value
        self.seen = None

    def predict(self, texts):
        self.seen = texts
        return [[self.value] * len(TRAITS)]


class ThreeMethodsTest(unittest.TestCase):
    def make_models(self, root):
        for folder in ("english_reference", "questionnaire_30"):
            (root / folder).mkdir()
            (root / folder / "bigfive.joblib").write_bytes(b"x")

    def test_trained_mode_uses_questionnaire_model(self):
        persian = FakeModel(0.6)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            with mock.patch.object(core.joblib, "load", return_value=persian) as load:
                result = core.predict("این یک متن آزمایشی فارسی است", root, mode="big_five_trained")
        self.assertEqual(Path(load.call_args.args[0]).parent.name, "questionnaire_30")
        self.assertEqual(result["mode"], "big_five")
        self.assertEqual(result["scores"][0]["score"], 60.0)

    def test_stale_pilot_folder_is_ignored(self):
        # The 16-respondent pilot model was archived; loading it silently would
        # present an older fit as the live model.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "questionnaire_16").mkdir()
            (root / "questionnaire_16" / "bigfive.joblib").write_bytes(b"x")
            self.assertIsNone(core.trained_model_path(root))
            self.assertFalse(core.questionnaire_metrics_path(root).is_file())

    def test_trained_mode_without_model_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                core.predict("این یک متن آزمایشی فارسی است", Path(tmp), mode="big_five_trained")

    def test_trained_mode_warns_when_validation_correlation_is_not_positive(self):
        persian = FakeModel(0.6)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            (root / "questionnaire_30" / "metrics.json").write_text(
                '{"participants": 30, "leave_one_out": {"pearson": -0.83}}', encoding="utf-8")
            with mock.patch.object(core.joblib, "load", return_value=persian):
                result = core.predict("این یک متن آزمایشی فارسی است", root, mode="big_five_trained")
        self.assertIn("-0.83", result["warning"])
        self.assertIn("۳۰", result["warning"])

    def test_trained_mode_warning_without_metrics_file_is_still_exploratory(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("اکتشافی", core.questionnaire_warning(Path(tmp)))

    def test_all_methods_report_scores(self):
        english = FakeModel(0.4)
        persian = FakeModel(0.6)
        loaded = {"english_reference": english, "questionnaire_30": persian}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            with mock.patch("personality_llm.gapgpt.translate_to_english", return_value="hello"), \
                 mock.patch("personality_llm.gapgpt.analyze", return_value={key: 0.5 for key in TRAITS}), \
                 mock.patch.object(core.joblib, "load", side_effect=lambda path: loaded[Path(path).parent.name]):
                result = core.predict_three_methods("سلام", root)
        self.assertEqual([m["key"] for m in result["methods"]], ["dataset", "llm", "questionnaire"])
        self.assertTrue(all(m["available"] for m in result["methods"]))
        self.assertEqual(english.seen, ["hello"])
        self.assertEqual(persian.seen, ["سلام"])
        self.assertEqual(result["methods"][1]["scores"][0]["score"], 50.0)

    def test_three_methods_carry_the_sample_note(self):
        loaded = {"english_reference": FakeModel(0.4), "questionnaire_30": FakeModel(0.6)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            (root / "comparison").mkdir()
            (root / "comparison" / "comparison.json").write_text(json.dumps({
                "methods": {"dataset_calibrated": {"n": 30, "per_trait": {
                    "agreeableness": {"true_high_share": 1.0}}}}}, ensure_ascii=False), encoding="utf-8")
            with mock.patch("personality_llm.gapgpt.translate_to_english", return_value="hello"), \
                 mock.patch("personality_llm.gapgpt.analyze", return_value={key: 0.5 for key in TRAITS}), \
                 mock.patch.object(core.joblib, "load", side_effect=lambda path: loaded[Path(path).parent.name]):
                result = core.predict_three_methods("سلام", root)
        self.assertIn("سازگاری", result["sample_note"])

    def test_failed_api_does_not_block_questionnaire(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            with mock.patch("personality_llm.gapgpt.translate_to_english", side_effect=RuntimeError("down")), \
                 mock.patch("personality_llm.gapgpt.analyze", side_effect=RuntimeError("down")), \
                 mock.patch.object(core.joblib, "load", return_value=FakeModel(0.5)):
                result = core.predict_three_methods("سلام", root)
        by_key = {m["key"]: m for m in result["methods"]}
        self.assertFalse(by_key["dataset"]["available"])
        self.assertFalse(by_key["llm"]["available"])
        self.assertTrue(by_key["questionnaire"]["available"])
        self.assertEqual(by_key["llm"]["error"], "down")

    def test_missing_model_files_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("personality_llm.gapgpt.analyze", return_value={key: 0.5 for key in TRAITS}):
                result = core.predict_three_methods("سلام", Path(tmp))
        by_key = {m["key"]: m for m in result["methods"]}
        self.assertFalse(by_key["dataset"]["available"])
        self.assertFalse(by_key["questionnaire"]["available"])
        self.assertTrue(by_key["llm"]["available"])

    def test_ensemble_averages_available_methods(self):
        loaded = {"english_reference": FakeModel(0.2), "questionnaire_30": FakeModel(0.6)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            with mock.patch("personality_llm.gapgpt.translate_to_english", return_value="hello"), \
                 mock.patch("personality_llm.gapgpt.analyze", return_value={key: 1.0 for key in TRAITS}), \
                 mock.patch.object(core.joblib, "load", side_effect=lambda path: loaded[Path(path).parent.name]):
                result = core.predict_three_methods("سلام", root)
        self.assertEqual(result["ensemble"]["scores"][0]["score"], 60.0)
        self.assertEqual(result["ensemble"]["methods"], ["dataset", "llm", "questionnaire"])

    def test_ensemble_needs_two_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("personality_llm.gapgpt.analyze", return_value={key: 0.5 for key in TRAITS}):
                result = core.predict_three_methods("سلام", Path(tmp))
        self.assertIsNone(result["ensemble"])

    def make_comparison(self, root, skills):
        """A comparison report whose per-method skill decides the combination."""
        report = {"methods": {}, "skill_vs_baseline": {}, "diagnosis": {}}
        for logical, skill in skills.items():
            name = COMPARISON_KEYS.get(logical, logical)
            report["methods"][name] = {"n": 30, "mean": {"pearson": 0.2 if skill > 0 else -0.1},
                                       "per_trait": {key: {"pearson": 0.2 if skill > 0 else -0.1,
                                                           "rankable": True} for key in TRAITS}}
            report["skill_vs_baseline"][name] = {"mean": skill}
            report["diagnosis"][name] = "above_baseline" if skill > 0 else "no_information"
        (root / "comparison").mkdir()
        (root / "comparison" / "comparison.json").write_text(
            json.dumps(report, ensure_ascii=False), encoding="utf-8")

    def test_ensemble_skips_a_method_without_positive_skill(self):
        # Averaging the near-constant questionnaire model into the two
        # informative methods measured worse than the constant mean.
        loaded = {"english_reference": FakeModel(0.2), "questionnaire_30": FakeModel(0.6)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            self.make_comparison(root, {"dataset": 0.12, "llm": 0.11, "trained_model": -0.02})
            with mock.patch("personality_llm.gapgpt.translate_to_english", return_value="hello"), \
                 mock.patch("personality_llm.gapgpt.analyze", return_value={key: 1.0 for key in TRAITS}), \
                 mock.patch.object(core.joblib, "load", side_effect=lambda path: loaded[Path(path).parent.name]):
                result = core.predict_three_methods("سلام", root)
        ensemble = result["ensemble"]
        self.assertEqual(ensemble["methods"], ["dataset", "llm"])
        self.assertEqual(ensemble["scores"][0]["score"], 60.0)
        self.assertFalse(ensemble["unverified"])
        self.assertEqual([item["key"] for item in ensemble["excluded"]], ["questionnaire"])
        self.assertIn("مهارت", ensemble["excluded"][0]["reason"])

    def test_ensemble_returns_the_only_informative_method_unmarked_as_average(self):
        loaded = {"english_reference": FakeModel(0.2), "questionnaire_30": FakeModel(0.6)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            self.make_comparison(root, {"dataset": 0.12, "llm": -0.3, "trained_model": -0.02})
            with mock.patch("personality_llm.gapgpt.translate_to_english", return_value="hello"), \
                 mock.patch("personality_llm.gapgpt.analyze", return_value={key: 1.0 for key in TRAITS}), \
                 mock.patch.object(core.joblib, "load", side_effect=lambda path: loaded[Path(path).parent.name]):
                result = core.predict_three_methods("سلام", root)
        ensemble = result["ensemble"]
        self.assertTrue(ensemble["single"])
        self.assertEqual(ensemble["methods"], ["dataset"])
        self.assertEqual(ensemble["scores"][0]["score"], 20.0)

    def test_ensemble_is_none_when_no_method_beats_the_baseline(self):
        loaded = {"english_reference": FakeModel(0.2), "questionnaire_30": FakeModel(0.6)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            self.make_comparison(root, {"dataset": -0.1, "llm": -0.2, "trained_model": -0.02})
            with mock.patch("personality_llm.gapgpt.translate_to_english", return_value="hello"), \
                 mock.patch("personality_llm.gapgpt.analyze", return_value={key: 1.0 for key in TRAITS}), \
                 mock.patch.object(core.joblib, "load", side_effect=lambda path: loaded[Path(path).parent.name]):
                result = core.predict_three_methods("سلام", root)
        self.assertIsNone(result["ensemble"])

    def test_dataset_method_applies_saved_calibration(self):
        loaded = {"english_reference": FakeModel(0.2), "questionnaire_30": FakeModel(0.6)}
        params = {"traits": {key: {"raw_mean": 0.2, "truth_mean": 0.8, "slope": 0.0}
                             for key in TRAITS}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            (root / "dataset_calibration.json").write_text(json.dumps(params), encoding="utf-8")
            with mock.patch("personality_llm.gapgpt.translate_to_english", return_value="hello"), \
                 mock.patch("personality_llm.gapgpt.analyze", return_value={key: 0.5 for key in TRAITS}), \
                 mock.patch.object(core.joblib, "load", side_effect=lambda path: loaded[Path(path).parent.name]):
                result = core.predict_three_methods("سلام", root)
        dataset = next(method for method in result["methods"] if method["key"] == "dataset")
        self.assertEqual(dataset["scores"][0]["score"], 80.0)
        self.assertIn("کالیبراسیون مقیاس", dataset["source"])
        self.assertIn("هم‌تراز شده", " ".join(dataset["reliability"]["reasons"]))

    def test_live_model_in_model_dir_takes_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_models(root)
            (root / "bigfive.joblib").write_bytes(b"x")
            self.assertEqual(core.trained_model_path(root), root / "bigfive.joblib")
            self.assertNotIn("16 ", core.questionnaire_warning(root))


if __name__ == "__main__":
    unittest.main()
