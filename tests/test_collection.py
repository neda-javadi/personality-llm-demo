import csv
import http.client
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from personality_llm.config import MIN_PARTICIPANTS
from personality_llm.core import TRAITS
from personality_llm.training.fit_live_model import train
from personality_llm.web import server

ROOT = Path(__file__).resolve().parents[1]


class SampleThresholdTests(unittest.TestCase):
    def test_default_target_is_thirty(self):
        self.assertEqual(MIN_PARTICIPANTS, 30)

    @staticmethod
    def _rows(count):
        row = type("Row", (), {"participant_id": "p", "text": "متن", "scores": [0.5] * 5,
                               "origin": "survey"})
        return [row() for _ in range(count)]

    def test_full_sample_does_not_ask_for_more_respondents(self):
        # At the 30-person ceiling, a short validation split is a split problem, not a
        # recruitment problem; asking for more respondents would mislead the study owner.
        groups = {"train": self._rows(20), "validation": self._rows(1),
                  "test_reserved": self._rows(9)}
        with tempfile.TemporaryDirectory() as directory, \
                patch("personality_llm.training.fit_live_model.read_participants",
                      return_value=(groups, {"questionnaire_ids": ["v1"]})):
            report = train(Path(directory) / "ignored.csv", Path(directory) / "models")
        self.assertEqual(report["status"], "collecting")
        self.assertEqual(report["blockers"], ["validation 1/2"])
        self.assertIn("sample size is complete", report["hint"])
        self.assertNotIn("still needed", report["hint"])

    def test_short_sample_still_asks_for_respondents(self):
        groups = {"train": self._rows(4), "validation": self._rows(3),
                  "test_reserved": self._rows(3)}
        with tempfile.TemporaryDirectory() as directory, \
                patch("personality_llm.training.fit_live_model.read_participants",
                      return_value=(groups, {"questionnaire_ids": ["v1"]})):
            report = train(Path(directory) / "ignored.csv", Path(directory) / "models")
        self.assertEqual(report["status"], "collecting")
        self.assertIn("total 10/30", report["blockers"])
        self.assertIn("more respondents are still needed", report["hint"])

    def test_collecting_status_reports_the_active_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "labeled.csv"
            with source.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["participant_id", "text", *TRAITS, "questionnaire_id"])
                for index in range(10):
                    writer.writerow([f"p{index}", f"متن شمارهٔ {index} برای آزمون آستانه", *[0.5] * 5, "v1"])
            report = train(source, Path(directory) / "models")
        self.assertEqual(report["status"], "collecting")
        self.assertIn(str(MIN_PARTICIPANTS), report["needed"])


class StatusReportTests(unittest.TestCase):
    def test_status_reports_progress_without_text(self):
        from personality_llm.training.collection_status import status
        source = ROOT / "data/raw/survey_export/Export_pilot.xlsx"
        if not source.is_file():
            self.skipTest("pilot export not available")
        report = status(source, 30)
        self.assertEqual(report["valid_respondents"], report["source_rows"])
        self.assertEqual(report["remaining"], 30 - report["valid_respondents"])
        self.assertNotIn("text", json.dumps(report, ensure_ascii=False).split('"skipped"')[0])


class PredictSwitchTests(unittest.TestCase):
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

    def post_predict(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            body = json.dumps({"text": "این یک متن آزمایشی فارسی است."}, ensure_ascii=False).encode("utf-8")
            connection.request("POST", "/api/predict", body=body,
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status
        finally:
            connection.close()

    def test_predict_can_be_disabled(self):
        with patch.dict("os.environ", {"PREDICT_ENABLED": "0"}), \
                patch.object(server, "predict") as predict:
            self.assertEqual(self.post_predict(), 403)
        predict.assert_not_called()

    def test_predict_is_enabled_by_default(self):
        with patch.dict("os.environ", {}, clear=False), \
                patch.object(server, "predict", return_value={"mode": "x"}):
            self.assertEqual(self.post_predict(), 200)


if __name__ == "__main__":
    unittest.main()
