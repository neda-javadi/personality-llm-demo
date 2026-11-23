import csv
import http.client
import io
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from personality_llm import core, history, trust
from personality_llm.core import TRAITS
from personality_llm.web import server

TEXT = "این یک متن آزمایشی فارسی برای بررسی تاریخچه و گزارش است و به اندازهٔ کافی بلند نوشته شده."


def scores(value):
    return [{"key": key, "label": label, "score": value} for key, label in TRAITS.items()]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class ReliabilityInfoTest(unittest.TestCase):
    def test_missing_reports_are_low_and_say_not_validated(self):
        with tempfile.TemporaryDirectory() as folder:
            info = trust.method_reliability(Path(folder))
        self.assertEqual({item["level"] for item in info.values()}, {"low"})
        self.assertTrue(all(item["reasons"] for item in info.values()))

    def test_methods_not_better_than_baseline_stay_low(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"trained_model": {"n": 200}},
                "skill_vs_baseline": {"trained_model": {"mean": -0.01}},
                "diagnosis": {"trained_model": "artificial_anticorrelation"}})
            info = trust.method_reliability(root)["questionnaire"]
        self.assertEqual(info["level"], "low")
        self.assertIn("leave-one-out", " ".join(info["reasons"]))

    def test_negative_correlation_caps_an_above_baseline_skill_at_low(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"llm": {"n": 30, "mean": {"pearson": -0.18},
                                    "per_trait": {"openness": {"pearson": -0.35},
                                                  "agreeableness": {"pearson": 0.47}}}},
                "skill_vs_baseline": {"llm": {"mean": 0.05}},
                "diagnosis": {"llm": "above_baseline"}})
            info = trust.method_reliability(root)["llm"]
        self.assertEqual(info["level"], "low")
        self.assertIn("ترتیب نمرهٔ افراد از این روش قابل اتکا نیست", " ".join(info["reasons"]))
        self.assertIn("گشودگی", " ".join(info["reasons"]))

    def test_calibrated_row_warns_that_the_interval_ignores_fit_uncertainty(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "dataset_calibration.json", {"traits": {}})
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"dataset_calibrated": {"n": 30, "mean": {"pearson": 0.26},
                                                   "per_trait": {}}},
                "skill_vs_baseline": {"dataset_calibrated": {"mean": 0.12}},
                "skill_uncertainty": {"dataset_calibrated": {"mean": {"skill_ci": [0.06, 0.17]}}},
                "diagnosis": {"dataset_calibrated": "above_baseline"}})
            info = trust.method_reliability(root)["dataset"]
        reasons = " ".join(info["reasons"])
        self.assertIn("عدم‌قطعیت خود برازش کالیبراسیون", reasons)
        self.assertIn("هم‌تراز شده است", reasons)

    def test_calibration_without_a_calibrated_row_falls_back_to_the_raw_measurement(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "dataset_calibration.json", {"traits": {}})
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"dataset_model": {"n": 30, "mean": {"pearson": 0.22}}},
                "skill_vs_baseline": {"dataset_model": {"mean": -0.36}},
                "diagnosis": {"dataset_model": "no_information"}})
            info = trust.method_reliability(root)["dataset"]
        self.assertEqual(info["level"], "low")
        self.assertAlmostEqual(info["skill"], -0.36)

    def test_all_traits_negative_is_reported_once(self):
        per_trait = {key: {"pearson": -0.4} for key in ("openness", "conscientiousness", "extraversion",
                                                       "agreeableness", "neuroticism")}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"trained_model": {"n": 30, "mean": {"pearson": -0.59}, "per_trait": per_trait}},
                "skill_vs_baseline": {"trained_model": {"mean": -0.02}},
                "diagnosis": {"trained_model": "artificial_anticorrelation"}})
            info = trust.method_reliability(root)["questionnaire"]
        self.assertIn("همبستگی با هر پنج ویژگی منفی است.", info["reasons"])

    def test_flat_predictions_are_low_and_say_ranking_is_undefined(self):
        per_trait = {key: {"pearson": None, "spread_ratio": 0.07, "rankable": False}
                     for key in ("openness", "conscientiousness", "extraversion",
                                 "agreeableness", "neuroticism")}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"trained_model": {"n": 30, "mean": {"pearson": None}, "per_trait": per_trait}},
                "skill_vs_baseline": {"trained_model": {"mean": 0.4}},
                "diagnosis": {"trained_model": "no_information"}})
            info = trust.method_reliability(root)["questionnaire"]
        self.assertEqual(info["level"], "low")
        self.assertEqual(info["ranked_traits"], 0)
        self.assertIn(trust.FLAT_OUTPUT_TEXT, info["reasons"])

    def test_partially_rankable_model_reports_how_many_traits(self):
        per_trait = {key: {"pearson": 0.55 if key == "agreeableness" else None,
                           "rankable": key == "agreeableness"}
                     for key in ("openness", "conscientiousness", "extraversion",
                                 "agreeableness", "neuroticism")}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"llm": {"n": 30, "mean": {"pearson": None}, "per_trait": per_trait}},
                "skill_vs_baseline": {"llm": {"mean": 0.12}},
                "diagnosis": {"llm": "no_information"}})
            info = trust.method_reliability(root)["llm"]
        self.assertEqual(info["ranked_traits"], 1)
        self.assertIn("پراکندگی پیش‌بینی فقط در ۱ ویژگی", " ".join(info["reasons"]))

    def test_accuracy_equal_to_always_high_is_called_out(self):
        # A constant predictor scores accuracy == share of respondents >= 0.5; the
        # report must not let that number pass as evidence of skill.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "questionnaire_30" / "metrics.json", {
                "participants": 30,
                "leave_one_out": {"accuracy": 0.8667, "pearson": None},
                "always_high_accuracy": 0.8667})
            info = trust.method_reliability(root)["questionnaire"]
        self.assertIn("همیشه بالا", " ".join(info["reasons"]))

    def test_level_rises_only_with_positive_skill_and_enough_participants(self):
        self.assertEqual(trust._level(0.2, 30, "above_baseline"), "medium")
        self.assertEqual(trust._level(0.2, 150, "above_baseline"), "high")
        self.assertEqual(trust._level(0.2, 16, "above_baseline"), "low")
        self.assertEqual(trust._level(0.2, 150, "no_information"), "low")
        self.assertEqual(trust._level(None, 150, None), "low")

    def test_interval_that_straddles_zero_forces_low(self):
        # A positive point estimate is not enough: with n=30 the interval decides.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"llm": {"n": 30, "mean": {"pearson": 0.25}}},
                "skill_vs_baseline": {"llm": {"mean": 0.12}},
                "skill_uncertainty": {"llm": {"mean": {"skill_ci": [-0.02, 0.24]}}},
                "diagnosis": {"llm": "above_baseline"}})
            info = trust.method_reliability(root)["llm"]
        self.assertEqual(info["level"], "low")
        self.assertEqual(info["skill_ci"], [-0.02, 0.24])
        self.assertIn("بازه صفر را در بر می‌گیرد", " ".join(info["reasons"]))

    def test_wholly_negative_interval_is_not_described_as_straddling_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"dataset_model": {"n": 30, "mean": {"pearson": 0.22}}},
                "skill_vs_baseline": {"dataset_model": {"mean": -0.3}},
                "skill_uncertainty": {"dataset_model": {"mean": {"skill_ci": [-0.6, -0.1]}}},
                "diagnosis": {"dataset_model": "below_baseline"}})
            info = trust.method_reliability(root)["dataset"]
        self.assertEqual(info["level"], "low")
        joined = " ".join(info["reasons"])
        self.assertIn("کل بازه زیر صفر است", joined)
        self.assertNotIn("صفر را در بر می‌گیرد", joined)

    def test_wholly_positive_interval_keeps_an_above_baseline_method_at_medium(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"llm": {"n": 30, "mean": {"pearson": 0.25}}},
                "skill_vs_baseline": {"llm": {"mean": 0.11}},
                "skill_uncertainty": {"llm": {"mean": {"skill_ci": [0.07, 0.15]}}},
                "diagnosis": {"llm": "above_baseline"}})
            info = trust.method_reliability(root)["llm"]
        self.assertEqual(info["level"], "medium")
        self.assertIn("کل بازه بالای صفر است", " ".join(info["reasons"]))

    def test_llm_self_reported_low_confidence_forces_low(self):
        base = {"level": "medium", "level_label": "متوسط", "reasons": ["x"]}
        info = trust.with_llm_confidence(base, 30.0, True)
        self.assertEqual(info["level"], "low")
        self.assertEqual(base["level"], "medium")
        self.assertIn("30.0", info["reasons"][0])

    def test_text_length_warning(self):
        self.assertIn("بسیار کوتاه", trust.text_length_warning("ا" * 20))
        self.assertIn("نسبتاً کوتاه", trust.text_length_warning("ا" * 200))
        self.assertIsNone(trust.text_length_warning("ا" * 400))

    def test_agreement_spread(self):
        methods = [{"available": True, "scores": scores(40.0)},
                   {"available": True, "scores": scores(80.0)},
                   {"available": False, "scores": []}]
        result = trust.agreement(methods)
        self.assertEqual(result["level"], "divergent")
        self.assertEqual(result["mean_spread"], 40.0)
        self.assertIsNone(trust.agreement(methods[:1]))

    def test_ensemble_takes_weakest_method(self):
        methods = [{"available": True, "reliability": {"level": "high"}},
                   {"available": True, "reliability": {"level": "low"}}]
        self.assertEqual(trust.ensemble_reliability(methods)["level"], "low")

    def test_zero_slope_trait_is_reported_as_fixed(self):
        # A zero slope is the negative-slope guard in the calibration fit: the
        # trait then returns the same score for every text, which the UI must say.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "llm_calibration.json", {"traits": {
                "openness": {"slope": 0.2}, "extraversion": {"slope": 0.0},
                "agreeableness": {"slope": 0.3}}})
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"llm_calibrated": {"n": 30, "mean": {"pearson": 0.25}, "per_trait": {
                    key: {"rankable": key != "extraversion"} for key in TRAITS}}},
                "skill_vs_baseline": {"llm_calibrated": {"mean": 0.11}},
                "skill_uncertainty": {"llm_calibrated": {"mean": {"skill_ci": [0.07, 0.15]}}},
                "diagnosis": {"llm_calibrated": "above_baseline"}})
            info = trust.method_reliability(root)["llm"]
        self.assertEqual(info["level"], "medium")
        self.assertEqual(info["trait_notes"]["extraversion"]["kind"], "flat")
        self.assertNotIn("openness", info["trait_notes"])
        self.assertNotIn("agreeableness", info["trait_notes"])
        self.assertIn("ثابت", " ".join(info["reasons"]))

    def test_unrankable_trait_without_zero_slope_is_called_narrow(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"trained_model": {"n": 30, "mean": {"pearson": None}, "per_trait": {
                    key: {"rankable": key == "openness"} for key in TRAITS}}},
                "skill_vs_baseline": {"trained_model": {"mean": 0.2}},
                "diagnosis": {"trained_model": "no_information"}})
            info = trust.method_reliability(root)["questionnaire"]
        self.assertEqual({note["kind"] for note in info["trait_notes"].values()}, {"narrow"})
        self.assertEqual(len(info["trait_notes"]), 4)

    def test_combination_marks_only_traits_fixed_in_every_member(self):
        methods = [
            {"key": "dataset", "available": True,
             "reliability": {"level": "medium", "trait_notes": {"neuroticism": {"kind": "flat"}}}},
            {"key": "llm", "available": True,
             "reliability": {"level": "medium", "trait_notes": {
                 "neuroticism": {"kind": "flat"}, "extraversion": {"kind": "flat"}}}}]
        combined = {"methods": ["dataset", "llm"]}
        info = trust.ensemble_reliability(methods, combined)
        self.assertEqual(list(info["trait_notes"]), ["neuroticism"])
        self.assertIn("ثابت", " ".join(info["reasons"]))

    def test_sample_note_names_traits_everyone_scored_high_on(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "comparison" / "comparison.json", {
                "methods": {"dataset_calibrated": {"n": 30, "per_trait": {
                    "openness": {"true_high_share": 0.4},
                    "agreeableness": {"true_high_share": 1.0}}}}})
            note = trust.sample_note(root)
        self.assertIn("سازگاری", note)
        self.assertNotIn("گشودگی", note)
        self.assertIn("۱۰۰٪", note)


class FakeModel:
    def __init__(self, value):
        self.value = value

    def predict(self, texts):
        return [[self.value] * len(TRAITS)]


class PredictCarriesReliabilityTest(unittest.TestCase):
    def test_all_methods_include_reliability_agreement_and_llm_confidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("english_reference", "questionnaire_30"):
                (root / name).mkdir()
                (root / name / "bigfive.joblib").write_bytes(b"x")
            llm = {key: 0.5 for key in TRAITS}
            llm["confidence"] = 0.3
            with patch("personality_llm.gapgpt.translate_to_english", return_value="hi"), \
                 patch("personality_llm.gapgpt.analyze", return_value=llm), \
                 patch.object(core.joblib, "load", return_value=FakeModel(0.4)):
                result = core.predict_three_methods("کوتاه", root)
        by_key = {method["key"]: method for method in result["methods"]}
        self.assertTrue(all("reliability" in method for method in result["methods"]))
        self.assertEqual(by_key["llm"]["confidence"], 30.0)
        self.assertEqual(by_key["llm"]["reliability"]["level"], "low")
        self.assertIn("agreement", result)
        self.assertEqual(result["ensemble"]["reliability"]["level"], "low")
        self.assertIn("بسیار کوتاه", result["text_warning"])


class HistoryStoreTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.patcher = patch.object(history, "DATABASE_PATH", Path(self.folder.name) / "history.sqlite3")
        self.patcher.start()
        self.result = {"mode": "big_five", "scores": scores(55.0),
                       "reliability": {"level": "low", "level_label": "پایین", "reasons": ["دلیل"]},
                       "note": "یادداشت"}

    def tearDown(self):
        self.patcher.stop()
        self.folder.cleanup()

    def test_save_list_get_delete(self):
        record_id = history.save(TEXT, self.result)
        items = history.list_items()
        self.assertEqual(items[0]["id"], record_id)
        self.assertEqual(items[0]["length"], len(TEXT))
        self.assertEqual(history.get(record_id)["text"], TEXT)
        history.delete(record_id)
        with self.assertRaises(history.HistoryError):
            history.get(record_id)
        with self.assertRaises(history.HistoryError):
            history.delete(record_id)

    def test_history_is_capped(self):
        with patch.object(history, "MAX_ITEMS", 3):
            for _ in range(5):
                history.save(TEXT, self.result)
        self.assertEqual(len(history.list_items()), 3)

    def test_clear_removes_everything(self):
        history.save(TEXT, self.result)
        history.save(TEXT, self.result)
        self.assertEqual(history.clear(), 2)
        self.assertEqual(history.list_items(), [])

    def test_csv_has_one_row_per_trait_and_neutralises_formulas(self):
        record = history.get(history.save(TEXT, self.result))
        record["result"]["scores"][0]["label"] = "=cmd()"
        raw = history.to_csv(record).decode("utf-8")
        self.assertTrue(raw.startswith("\ufeff"))
        rows = list(csv.reader(io.StringIO(raw.lstrip("\ufeff"))))
        self.assertEqual(len(rows), 1 + len(TRAITS))
        self.assertEqual(rows[1][7], "'=cmd()")
        self.assertEqual(rows[1][rows[0].index("reliability_level")], "پایین")

    def test_html_report_escapes_text(self):
        record = history.get(history.save("<script>alert(1)</script> " + TEXT, self.result))
        page = history.to_html(record).decode("utf-8")
        self.assertNotIn("<script>alert", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("سطح اطمینان", page)

    def test_html_report_shows_partial_rankable_traits(self):
        result = dict(self.result, reliability=dict(self.result["reliability"], ranked_traits=2))
        record = history.get(history.save(TEXT, result))
        page = history.to_html(record).decode("utf-8")
        self.assertIn("ویژگی‌های قابل‌رتبه‌بندی: ۲ از ۵", page)

    def test_csv_and_html_mark_a_fixed_trait(self):
        reliability = dict(self.result["reliability"],
                           trait_notes={"extraversion": {"kind": "flat", "label": "برون‌گرایی",
                                                         "text": "ثابت است"}})
        record = history.get(history.save(TEXT, dict(self.result, reliability=reliability)))
        rows = list(csv.reader(io.StringIO(history.to_csv(record).decode("utf-8").lstrip("\ufeff"))))
        self.assertEqual(rows[0][-1], "trait_caveat")
        self.assertEqual(rows[3][-1], "flat")
        page = history.to_html(record).decode("utf-8")
        self.assertIn("ثابت", page)

    def test_html_report_shows_sample_note(self):
        record = history.get(history.save(TEXT, dict(self.result, sample_note="همه سازگاری بالا گرفتند")))
        self.assertIn("همه سازگاری بالا گرفتند", history.to_html(record).decode("utf-8"))

    def test_html_report_hides_ranked_line_when_all_traits_rank(self):
        result = dict(self.result, reliability=dict(self.result["reliability"], ranked_traits=5))
        record = history.get(history.save(TEXT, result))
        page = history.to_html(record).decode("utf-8")
        self.assertNotIn("قابل‌رتبه‌بندی", page)

    def test_all_methods_result_flattens_with_ensemble(self):
        result = {"mode": "big_five_all", "methods": [
            {"title": "الف", "scores": scores(10.0), "available": True},
            {"title": "ب", "scores": [], "available": False, "error": "خطا"}],
            "ensemble": {"title": "میانگین", "scores": scores(10.0)}}
        self.assertEqual([section["title"] for section in history.sections(result)], ["الف", "ب", "میانگین"])

    def test_pdf_without_browser_gives_clear_error(self):
        record = history.get(history.save(TEXT, self.result))
        with patch.object(history, "find_browser", return_value=None):
            with self.assertRaises(history.HistoryError):
                history.to_pdf(record)


class HistoryEndpointsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.thread = threading.Thread(target=cls.app.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.app.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.app.shutdown()
        cls.app.server_close()
        cls.thread.join()

    def setUp(self):
        server.reset_rate_limits()
        self.folder = tempfile.TemporaryDirectory()
        self.patchers = [patch.object(history, "DATABASE_PATH", Path(self.folder.name) / "h.sqlite3"),
                         patch.dict("os.environ", {"HISTORY_ENABLED": "1"})]
        for patcher in self.patchers:
            patcher.start()

    def tearDown(self):
        for patcher in self.patchers:
            patcher.stop()
        self.folder.cleanup()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
            connection.request(method, path, body=payload, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()
        finally:
            connection.close()

    def predict_and_save(self):
        result = {"mode": "big_five", "scores": scores(50.0)}
        with patch.object(server, "predict", return_value=result):
            status, _, raw = self.request("POST", "/api/predict",
                                          {"text": TEXT, "mode": "big_five_trained", "save": True},
                                          {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        return json.loads(raw)["history_id"]

    def test_save_list_report_and_delete_flow(self):
        record_id = self.predict_and_save()
        status, _, raw = self.request("GET", "/api/history")
        self.assertEqual(json.loads(raw)["items"][0]["id"], record_id)
        status, content_type, raw = self.request("GET", f"/api/report/{record_id}.csv")
        self.assertEqual(status, 200)
        self.assertIn("text/csv", content_type)
        status, content_type, raw = self.request("GET", f"/api/report/{record_id}.html")
        self.assertEqual(status, 200)
        with patch.object(history, "to_pdf", return_value=b"%PDF-1.4"):
            status, content_type, raw = self.request("GET", f"/api/report/{record_id}.pdf")
        self.assertEqual((status, content_type, raw), (200, "application/pdf", b"%PDF-1.4"))
        status, _, _ = self.request("DELETE", f"/api/history/{record_id}")
        self.assertEqual(status, 200)
        status, _, _ = self.request("GET", f"/api/report/{record_id}.csv")
        self.assertEqual(status, 404)

    def test_predict_without_save_flag_stores_nothing(self):
        with patch.object(server, "predict", return_value={"mode": "big_five", "scores": scores(50.0)}):
            self.request("POST", "/api/predict", {"text": TEXT, "mode": "big_five_trained"},
                         {"Content-Type": "application/json"})
        self.assertEqual(history.list_items(), [])

    def test_disabled_history_refuses_everything(self):
        with patch.dict("os.environ", {"HISTORY_ENABLED": "0"}):
            self.assertEqual(self.request("GET", "/api/history")[0], 403)
            self.assertEqual(self.request("DELETE", "/api/history")[0], 403)
            with patch.object(server, "predict", return_value={"mode": "big_five", "scores": []}):
                status, _, _ = self.request("POST", "/api/predict", {"text": TEXT, "save": True},
                                            {"Content-Type": "application/json"})
        self.assertEqual(status, 403)
        self.assertEqual(history.list_items(), [])

    def test_foreign_origin_and_bad_ids_are_rejected(self):
        record_id = self.predict_and_save()
        self.assertEqual(self.request("GET", "/api/history", headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.request("DELETE", f"/api/history/{record_id}",
                                      headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.request("GET", "/api/report/..%2f..%2fx.csv")[0], 404)
        self.assertEqual(self.request("GET", "/api/history/zzzz")[0], 404)

    def test_report_downloads_are_rate_limited(self):
        record_id = self.predict_and_save()
        with patch.dict(server.RATE_LIMITS, {"report": 2}):
            statuses = [self.request("GET", f"/api/report/{record_id}.csv")[0] for _ in range(3)]
        self.assertEqual(statuses, [200, 200, 429])

    def test_status_exposes_history_flag(self):
        status, _, raw = self.request("GET", "/api/status")
        self.assertTrue(json.loads(raw)["history_enabled"])


if __name__ == "__main__":
    unittest.main()
