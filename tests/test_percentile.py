import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from personality_llm import core, history, trust
from personality_llm.core import TRAITS
from personality_llm.training import reference_distribution as builder

SAMPLE = [0.5, 0.6, 0.7, 0.8, 0.9]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def distribution_file(root, values=None):
    write_json(root / "reference_distribution.json",
               {"n": len(values or SAMPLE), "traits": {key: values or SAMPLE for key in TRAITS}})


def calibration_file(root, name, slope, raw_mean=0.5, truth_mean=0.75):
    write_json(root / name, {"traits": {key: {"slope": slope, "raw_mean": raw_mean,
                                              "truth_mean": truth_mean} for key in TRAITS}})


class FakeModel:
    def __init__(self, value):
        self.value = value

    def predict(self, texts):
        return [[self.value] * len(TRAITS)]


class PercentileTest(unittest.TestCase):
    def test_percentile_counts_ties_as_half(self):
        self.assertEqual(trust.percentile_of(70, SAMPLE), 50)
        self.assertEqual(trust.percentile_of(70, [0.7] * 4), 50)

    def test_percentile_edges(self):
        self.assertEqual(trust.percentile_of(0, SAMPLE), 0)
        self.assertEqual(trust.percentile_of(100, SAMPLE), 100)
        self.assertEqual(trust.percentile_of(10, SAMPLE), 0)

    def test_percentile_without_values_is_none(self):
        self.assertIsNone(trust.percentile_of(50, []))
        self.assertIsNone(trust.percentile_band(None))

    def test_band_boundaries(self):
        self.assertEqual(trust.percentile_band(trust.LOW_PERCENTILE), "low")
        self.assertEqual(trust.percentile_band(trust.LOW_PERCENTILE + 1), "mid")
        self.assertEqual(trust.percentile_band(trust.HIGH_PERCENTILE - 1), "mid")
        self.assertEqual(trust.percentile_band(trust.HIGH_PERCENTILE), "high")


class ReferenceDistributionTest(unittest.TestCase):
    def test_valid_file_is_sorted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            distribution_file(root, [0.9, 0.5, 0.7])
            loaded = trust.reference_distribution(root)
        self.assertEqual(set(loaded), set(TRAITS))
        self.assertEqual(loaded["openness"], [0.5, 0.7, 0.9])

    def test_missing_file_gives_empty(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(trust.reference_distribution(Path(folder)), {})

    def test_malformed_file_gives_empty(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "reference_distribution.json").write_text("{not json", encoding="utf-8")
            self.assertEqual(trust.reference_distribution(root), {})
            write_json(root / "reference_distribution.json",
                       {"traits": {key: ["x"] for key in TRAITS}})
            self.assertEqual(trust.reference_distribution(root), {})

    def test_incomplete_traits_give_empty(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "reference_distribution.json", {"traits": {"openness": SAMPLE}})
            self.assertEqual(trust.reference_distribution(root), {})

    def test_builder_reads_labeled_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labeled.csv"
            lines = [",".join(TRAITS)] + [",".join(str(value) for _ in TRAITS) for value in (0.8, 0.6)]
            path.write_text("\n".join(lines), encoding="utf-8")
            data = builder.build(path)
        self.assertEqual(data["n"], 2)
        self.assertEqual(data["traits"]["openness"], [0.6, 0.8])

    def test_builder_rejects_empty_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labeled.csv"
            path.write_text(",".join(TRAITS), encoding="utf-8")
            with self.assertRaises(ValueError):
                builder.build(path)


class RangeTest(unittest.TestCase):
    def test_range_is_the_calibrated_output_for_raw_zero_and_one(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            calibration_file(root, "llm_calibration.json", slope=0.2)
            ranges = trust.method_ranges("llm", root)
        self.assertEqual(ranges["agreeableness"], [65.0, 85.0])

    def test_range_is_clipped_to_the_scale(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            calibration_file(root, "dataset_calibration.json", slope=3.0)
            self.assertEqual(trust.method_ranges("dataset", root)["openness"], [0.0, 100.0])

    def test_range_for_unknown_method_or_missing_file_is_empty(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(trust.method_ranges("questionnaire", Path(folder)), {})
            self.assertEqual(trust.method_ranges("llm", Path(folder)), {})

    def test_mean_ranges_average_lows_and_highs(self):
        first = {key: [60.0, 80.0] for key in TRAITS}
        second = {key: [40.0, 100.0] for key in TRAITS}
        self.assertEqual(trust.mean_ranges([first, second])["openness"], [50.0, 90.0])

    def test_mean_ranges_is_empty_when_a_method_has_no_range(self):
        self.assertEqual(trust.mean_ranges([{key: [0, 1] for key in TRAITS}, {}]), {})
        self.assertEqual(trust.mean_ranges([]), {})


class ProfilePercentileTest(unittest.TestCase):
    def scores(self, value):
        return [{"key": key, "label": label, "score": value} for key, label in TRAITS.items()]

    def means(self):
        return {key: 0.7 for key in TRAITS}

    def test_hostile_and_warm_land_in_different_bands(self):
        distribution = {key: SAMPLE for key in TRAITS}
        hostile = trust.relative_profile(self.scores(52), self.means(), distribution=distribution)
        warm = trust.relative_profile(self.scores(85), self.means(), distribution=distribution)
        self.assertEqual(hostile["rows"][0]["band"], "low")
        self.assertEqual(warm["rows"][0]["band"], "high")
        self.assertLess(hostile["rows"][0]["percentile"], warm["rows"][0]["percentile"])
        self.assertEqual(hostile["sample_size"], 5)

    def test_flat_trait_gets_no_percentile(self):
        distribution = {key: SAMPLE for key in TRAITS}
        profile = trust.relative_profile(self.scores(60), self.means(), flat={"extraversion"},
                                         distribution=distribution)
        by_key = {row["key"]: row for row in profile["rows"]}
        self.assertNotIn("percentile", by_key["extraversion"])
        self.assertIn("percentile", by_key["openness"])

    def test_without_distribution_rows_are_unchanged(self):
        profile = trust.relative_profile(self.scores(60), self.means())
        self.assertNotIn("percentile", profile["rows"][0])
        self.assertIsNone(profile["sample_size"])

    def test_ranges_carry_their_percentiles(self):
        distribution = {key: SAMPLE for key in TRAITS}
        ranges = {key: [60.0, 95.0] for key in TRAITS}
        profile = trust.relative_profile(self.scores(70), self.means(), distribution=distribution,
                                         ranges=ranges)
        self.assertEqual(profile["rows"][0]["range"], [60.0, 95.0])
        self.assertEqual(profile["rows"][0]["range_percentile"], [30, 100])


class PipelineTest(unittest.TestCase):
    def test_hostile_text_ranks_low_even_above_50_but_constant_model_does_not_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trained = root / "questionnaire_30" / "bigfive.joblib"
            trained.parent.mkdir()
            trained.touch()
            distribution_file(root, [0.55, 0.66, 0.77, 0.81, 0.84, 0.90])
            calibration_file(root, "llm_calibration.json", slope=0.30, raw_mean=0.52,
                             truth_mean=0.77)
            write_json(root / "comparison" / "comparison.json", {"methods": {"trained_model": {
                "n": 30, "per_trait": {key: {"rankable": False} for key in TRAITS}}}})

            def analyze(text):
                return dict.fromkeys(TRAITS, 0.5) | {
                    "agreeableness": 0.02 if "تحقیر" in text else 0.92,
                    "confidence": 0.9,
                }

            with mock.patch("personality_llm.gapgpt.analyze", side_effect=analyze), \
                 mock.patch.object(core.joblib, "load", return_value=FakeModel(0.77)):
                hostile = core.predict("برای سود خودم دیگران را تحقیر می‌کنم.", root, "big_five_all")
                warm = core.predict("به دیگران کمک می‌کنم و به حرفشان گوش می‌دهم.", root, "big_five_all")

        for result, band, raw in ((hostile, "low", 2.0), (warm, "high", 92.0)):
            methods = {method["key"]: method for method in result["methods"]}
            llm = methods["llm"]
            row = next(row for row in llm["profile"]["rows"] if row["key"] == "agreeableness")
            self.assertGreater(row["score"], 50)
            self.assertEqual(row["band"], band)
            self.assertEqual(next(x["score"] for x in llm["raw_scores"] if x["key"] == "agreeableness"), raw)
            profile = methods["questionnaire"]["profile"]
            row = next(row for row in profile["rows"] if row["key"] == "agreeableness")
            self.assertEqual(row["direction"], "narrow")
            self.assertNotIn("percentile", row)
            self.assertIsNone(profile["distinctive"])

    def test_three_methods_profile_has_percentiles_and_ranges(self):
        loaded = {"english_reference": FakeModel(0.4), "questionnaire_30": FakeModel(0.6)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in loaded:
                (root / folder).mkdir()
                (root / folder / "bigfive.joblib").write_bytes(b"x")
            distribution_file(root)
            calibration_file(root, "llm_calibration.json", slope=0.2)
            calibration_file(root, "dataset_calibration.json", slope=0.5)
            with mock.patch("personality_llm.gapgpt.translate_to_english", return_value="hello"), \
                 mock.patch("personality_llm.gapgpt.analyze", return_value={key: 0.5 for key in TRAITS}), \
                 mock.patch.object(core.joblib, "load", side_effect=lambda path: loaded[Path(path).parent.name]):
                result = core.predict_three_methods("سلام", root)
        llm = next(method for method in result["methods"] if method["key"] == "llm")
        row = llm["profile"]["rows"][0]
        self.assertIn("percentile", row)
        self.assertEqual(row["range"], [65.0, 85.0])
        self.assertIsNotNone(result["profile"])


class HistoryPercentileTest(unittest.TestCase):
    def record(self, with_percentile):
        rows = [{"key": key, "label": label, "score": 60.0, "reference": 70.0, "delta": -10.0,
                 "direction": "below"} for key, label in TRAITS.items()]
        if with_percentile:
            for row in rows:
                row.update(percentile=12, band="low")
        result = {"mode": "big_five",
                  "scores": [{"key": key, "label": label, "score": 60.0} for key, label in TRAITS.items()],
                  "reliability": {"level": "low", "level_label": "پایین", "reasons": []},
                  "profile": {"rows": rows}}
        return {"id": "abc", "created_at": "2026-01-01", "mode": "big_five", "text": "متن",
                "text_sha256": "x", "result": result}

    def test_csv_has_percentile_column(self):
        raw = history.to_csv(self.record(True)).decode("utf-8").lstrip("\ufeff")
        rows = list(csv.reader(io.StringIO(raw)))
        self.assertEqual(rows[1][rows[0].index("percentile_in_sample")], "12")

    def test_old_record_without_percentile_still_renders(self):
        record = self.record(False)
        raw = history.to_csv(record).decode("utf-8").lstrip("\ufeff")
        rows = list(csv.reader(io.StringIO(raw)))
        self.assertEqual(rows[1][rows[0].index("percentile_in_sample")], "")
        page = history.to_html(record).decode("utf-8")
        self.assertNotIn("صدک یعنی", page)

    def test_html_shows_percentile_and_band(self):
        page = history.to_html(self.record(True)).decode("utf-8")
        self.assertIn("صدک در نمونه", page)
        self.assertIn("پایین‌تر از بیشتر نمونه", page)


if __name__ == "__main__":
    unittest.main()
