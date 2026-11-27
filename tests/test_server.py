import http.client
import json
import re
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from personality_llm.web import server

TEXT = "این یک متن آزمایشی فارسی برای بررسی سرور است."


class ServerGuardTests(unittest.TestCase):
    def setUp(self):
        server.reset_rate_limits()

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

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            payload = body if isinstance(body, bytes) else (
                json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
            )
            connection.request(method, path, body=payload, headers=headers or {})
            response = connection.getresponse()
            data = response.read()
            if response.getheader("Content-Type").startswith("application/json"):
                data = json.loads(data)
            return response.status, data
        finally:
            connection.close()

    def post(self, path, body, **extra):
        headers = {"Content-Type": "application/json"}
        headers.update(extra)
        return self.request("POST", path, body, headers)

    def test_defense_report_is_bundled_without_running_models(self):
        with patch.object(server, "predict") as predict, patch.object(server.speech, "synthesize") as read:
            status, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        predict.assert_not_called()
        read.assert_not_called()
        page = page.decode("utf-8")
        sample, snapshot = (
            json.loads(re.search(r'id="' + name + r'">(.*?)</script>', page, re.S)[1])
            for name in ("defenseDemoData", "defenseSnapshot")
        )
        self.assertEqual(snapshot["sample"], sample)
        self.assertEqual(len(snapshot["results"]), 2)
        for result in snapshot["results"]:
            self.assertEqual(result["mode"], "big_five_all")
            self.assertEqual({m["key"] for m in result["methods"] if m["available"]},
                             {"dataset", "llm", "questionnaire"})

    def test_predict_rejects_foreign_origin(self):
        with patch.object(server, "predict") as predict:
            status, data = self.post("/api/predict", {"text": TEXT}, Origin="http://evil.example")
        self.assertEqual(status, 403)
        predict.assert_not_called()

    def test_predict_accepts_same_origin(self):
        with patch.object(server, "predict", return_value={"mode": "writing_style"}) as predict:
            status, data = self.post("/api/predict", {"text": TEXT},
                                     Origin=f"http://127.0.0.1:{self.port}")
        self.assertEqual(status, 200)
        predict.assert_called_once()

    def test_offline_style_works_with_a_separate_survey_model_directory(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(server, "MODEL_DIR", Path(directory)), \
             patch.object(server, "settings", return_value={}):
            status, data = self.post("/api/predict", {"text": TEXT, "mode": "writing_style"})
        self.assertEqual(status, 200)
        self.assertEqual(data["mode"], "writing_style")
        self.assertTrue(data["label"])
        self.assertEqual(len(data["scores"]), 6)

    def test_predict_requires_json_content_type(self):
        with patch.object(server, "predict") as predict:
            status, data = self.request("POST", "/api/predict", {"text": TEXT},
                                        {"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        predict.assert_not_called()

    def test_evidence_only_returns_a_verbatim_passage_without_contact_details(self):
        quote = "در اختلاف‌ها اول حرف طرف مقابل را گوش می‌دهم."
        text = "نشانی من person@example.test است. " + quote
        traits = [{"key": "agreeableness", "direction": "above"}]
        with patch("personality_llm.evidence._complete", return_value='{"trait":"agreeableness","passage":0}') as complete, \
             patch.object(server.history, "save") as save:
            status, data = self.post("/api/evidence", {"text": text, "traits": traits, "save": True})
        self.assertEqual(status, 200)
        self.assertEqual(data["evidence"], {**traits[0], "quote": quote})
        self.assertNotIn("person@example.test", complete.call_args.args[0][1]["content"])
        save.assert_not_called()

    def test_evidence_rejects_invalid_model_selection(self):
        traits = [{"key": "agreeableness", "direction": "above"}]
        with patch("personality_llm.evidence._complete", return_value='{"trait":"agreeableness","passage":99}'):
            status, data = self.post("/api/evidence", {"text": TEXT, "traits": traits})
        self.assertEqual(status, 200)
        self.assertIsNone(data["evidence"])

    def test_survey_routes_keep_the_same_guards(self):
        status, data = self.post("/api/survey/withdraw", {"receipt": "x"}, Origin="http://evil.example")
        self.assertEqual(status, 403)

    def test_unknown_route_is_404(self):
        status, data = self.post("/api/other", {})
        self.assertEqual(status, 404)

    def test_oversized_body_is_rejected(self):
        status, data = self.post("/api/predict", {"text": "ا" * 60000})
        self.assertEqual(status, 413)

    def test_unexpected_error_returns_json_500(self):
        with patch.object(server, "predict", side_effect=KeyError("boom")):
            status, data = self.post("/api/predict", {"text": TEXT})
        self.assertEqual(status, 500)
        self.assertNotIn("boom", json.dumps(data, ensure_ascii=False))

    def test_invalid_input_is_400(self):
        status, data = self.post("/api/predict", {"text": 12})
        self.assertEqual(status, 400)

    def test_status_reports_trained_model_availability(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(server, "MODEL_DIR", root):
                status, data = self.request("GET", "/api/status")
                self.assertFalse(data["trained_available"])
                (root / "questionnaire_30").mkdir()
                (root / "questionnaire_30" / "bigfive.joblib").write_bytes(b"x")
                status, data = self.request("GET", "/api/status")
        self.assertEqual(status, 200)
        self.assertTrue(data["trained_available"])

    def test_status_reports_per_method_health(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "english_reference").mkdir()
            (root / "english_reference" / "bigfive.joblib").write_bytes(b"x")
            with patch.object(server, "MODEL_DIR", root), \
                 patch.object(server, "settings", return_value={
                     "GAPGPT_API_KEY": "k", "GAPGPT_MODEL": "m", "GAPGPT_BASE_URL": "https://x"}):
                status, data = self.request("GET", "/api/status")
        self.assertEqual(data["methods"], {"dataset": True, "llm": True, "questionnaire": False})

    def test_query_string_does_not_break_get_routes(self):
        status, data = self.request("GET", "/api/status?x=1")
        self.assertEqual(status, 200)

    def test_cross_site_fetch_metadata_is_rejected(self):
        with patch.object(server, "predict") as predict:
            status, data = self.post("/api/predict", {"text": TEXT}, **{"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(status, 403)
        predict.assert_not_called()

    def test_speech_posts_require_same_origin_and_local_server(self):
        with (patch.object(server.speech, "transcribe") as transcribe,
              patch.object(server.speech, "synthesize") as synthesize):
            status, _ = self.request("POST", "/api/speech/transcribe", b"audio", {
                "Content-Type": "audio/webm", "Origin": "https://unrelated.example",
            })
            self.assertEqual(status, 403)
            with patch.object(server, "_bound_to_loopback", False):
                status, _ = self.post("/api/speech/read", {"text": TEXT})
            self.assertEqual(status, 403)
            transcribe.assert_not_called()
            synthesize.assert_not_called()

    def test_configured_speech_returns_transcript_and_audio(self):
        config = {"GAPGPT_API_KEY": "mock", "GAPGPT_BASE_URL": "https://api.gapgpt.app/v1"}
        with (patch.object(server, "settings", return_value=config),
              patch.object(server.speech, "transcribe", return_value=TEXT) as transcribe,
              patch.object(server.speech, "synthesize", return_value=b"mock-wav") as synthesize):
            status, data = self.request("POST", "/api/speech/transcribe", b"mock-recording", {
                "Content-Type": "audio/webm; codecs=opus",
            })
            self.assertEqual((status, data), (200, {"text": TEXT}))
            self.assertEqual(self.post("/api/speech/read", {"text": TEXT}), (200, b"mock-wav"))
        transcribe.assert_called_once_with(b"mock-recording", "audio/webm", config)
        synthesize.assert_called_once_with(TEXT, config)

    def test_model_trial_rejects_user_text_and_does_not_save_history(self):
        config = {"GAPGPT_API_KEY": "mock", "GAPGPT_MODEL": "model", "GAPGPT_BASE_URL": "https://test.example"}
        with (patch.object(server, "settings", return_value=config),
              patch.object(server.model_trial, "evaluate", return_value={"results": []}) as evaluate,
              patch.object(server.history, "save") as save):
            self.assertEqual(self.post("/api/model-trial", {"text": TEXT})[0], 400)
            self.assertEqual(self.post("/api/model-trial", {}), (200, {"results": []}))
        evaluate.assert_called_once_with(config)
        save.assert_not_called()

    def test_predict_is_rate_limited_per_client(self):
        with patch.dict(server.RATE_LIMITS, {"/api/predict": 3}), \
             patch.object(server, "predict", return_value={"ok": True}):
            statuses = [self.post("/api/predict", {"text": TEXT})[0] for _ in range(5)]
        self.assertEqual(statuses, [200, 200, 200, 429, 429])

    def test_survey_routes_share_their_own_limit(self):
        with patch.dict(server.RATE_LIMITS, {"survey": 2, "/api/predict": 50}), \
             patch.object(server, "predict", return_value={"ok": True}):
            first = self.post("/api/survey/withdraw", {"receipt": "x"}, Origin="http://evil.example")
            second = self.post("/api/survey", {}, Origin="http://evil.example")
            third = self.post("/api/survey/withdraw", {"receipt": "x"})
            predicted = self.post("/api/predict", {"text": TEXT})
        self.assertEqual([first[0], second[0], third[0]], [403, 403, 429])
        self.assertEqual(predicted[0], 200)

    def test_rate_window_expires(self):
        server.reset_rate_limits()
        with patch.dict(server.RATE_LIMITS, {"survey": 1}):
            self.assertFalse(server.rate_limited("1.2.3.4", "survey", now=0))
            self.assertTrue(server.rate_limited("1.2.3.4", "survey", now=10))
            self.assertFalse(server.rate_limited("1.2.3.4", "survey", now=61))
            self.assertFalse(server.rate_limited("5.6.7.8", "survey", now=10))

    def test_limit_zero_disables_the_check(self):
        with patch.dict(server.RATE_LIMITS, {"survey": 0}):
            self.assertFalse(any(server.rate_limited("9.9.9.9", "survey", now=0) for _ in range(50)))

    def test_withdraw_removes_deployed_models(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "bigfive.joblib").write_bytes(b"x")
            (root / "bigfive_metrics.json").write_text("{}", encoding="utf-8")
            with patch.object(server, "MODEL_DIR", root), \
                 patch.object(server.store, "withdraw"), \
                 patch.object(server, "schedule_training"):
                status, data = self.post("/api/survey/withdraw", {"receipt": "r" * 30})
            self.assertEqual(status, 200)
            self.assertFalse((root / "bigfive.joblib").exists())
            self.assertFalse((root / "bigfive_metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
