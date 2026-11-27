import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from personality_llm import core
from personality_llm.core import TRAITS
from personality_llm.training import llm_calibration


class CalibrationTests(unittest.TestCase):
    def test_fit_recenters_biased_scores(self):
        rng = np.random.default_rng(1)
        truth = 0.6 + 0.1 * rng.standard_normal((20, 5))
        raw = truth - 0.3
        params = llm_calibration.fit(raw, truth, shrinkage=0.0)
        calibrated = np.array([llm_calibration.apply(row, params) for row in raw])
        self.assertLess(np.abs(calibrated - truth).mean(), np.abs(raw - truth).mean() / 10)

    def test_shrinkage_pulls_uninformative_slope_to_zero(self):
        rng = np.random.default_rng(2)
        raw = rng.random((16, 5))
        truth = np.full((16, 5), 0.5)
        params = llm_calibration.fit(raw, truth, shrinkage=0.5)
        for key in TRAITS:
            self.assertAlmostEqual(params["traits"][key]["slope"], 0.0)

    def test_fit_needs_three_samples(self):
        with self.assertRaises(ValueError):
            llm_calibration.fit(np.zeros((2, 5)), np.zeros((2, 5)))

    def test_leave_one_out_shape(self):
        rng = np.random.default_rng(3)
        result = llm_calibration.leave_one_out(rng.random((6, 5)), rng.random((6, 5)))
        self.assertEqual(result.shape, (6, 5))

    def test_held_out_target_cannot_change_its_own_calibrated_prediction(self):
        raw = np.repeat(np.linspace(0.2, 0.5, 6)[:, None], 5, axis=1)
        truth = raw + 0.1
        before = llm_calibration.leave_one_out(raw, truth)
        truth[2] += 0.25
        after = llm_calibration.leave_one_out(raw, truth)
        np.testing.assert_allclose(before[2], after[2])
        self.assertGreater(np.max(np.abs(before[3] - after[3])), 0.01)

    def test_llm_scores_use_calibration_file_when_present(self):
        result = {key: 0.2 for key in TRAITS}
        params = {"traits": {key: {"raw_mean": 0.2, "truth_mean": 0.7, "slope": 0.0} for key in TRAITS}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_only, raw = core.llm_scores_from(result, root)
            self.assertIsNone(raw)
            self.assertEqual(raw_only, [0.2] * 5)
            (root / "llm_calibration.json").write_text(json.dumps(params), encoding="utf-8")
            calibrated, raw = core.llm_scores_from(result, root)
        self.assertEqual(raw, [0.2] * 5)
        self.assertEqual(calibrated, [0.7] * 5)

    def test_llm_method_in_three_methods_is_calibrated(self):
        result = {key: 0.2 for key in TRAITS}
        result["confidence"] = 0.9
        params = {"traits": {key: {"raw_mean": 0.2, "truth_mean": 0.7, "slope": 0.0} for key in TRAITS}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "llm_calibration.json").write_text(json.dumps(params), encoding="utf-8")
            with mock.patch("personality_llm.gapgpt.analyze", return_value=result):
                response = core.predict_three_methods("این یک متن آزمایشی فارسی است", root)
        llm = next(method for method in response["methods"] if method["key"] == "llm")
        self.assertTrue(llm["available"])
        self.assertEqual(llm["scores"][0]["score"], 70.0)


if __name__ == "__main__":
    unittest.main()
