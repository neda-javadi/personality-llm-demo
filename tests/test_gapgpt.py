"""Contract checks using a local fake chat-completions server; no paid API calls."""

import json
import csv
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from personality_llm.gapgpt import GapGPTError, analyze
from personality_llm.web.server import Handler as AppHandler


class FakeAPI(BaseHTTPRequestHandler):
    received = None
    confidence = 0.55

    def do_POST(self):
        self.__class__.received = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        result = {"choices": [{"message": {"content": json.dumps({
            "openness": 0.7, "conscientiousness": 0.6, "extraversion": 0.4,
            "agreeableness": 0.8, "neuroticism": 0.3, "confidence": self.confidence,
        })}}]}
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class APIContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI)
        cls.thread = threading.Thread(target=cls.api.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.api.server_address[1]}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.api.shutdown()
        cls.api.server_close()
        cls.thread.join()

    def setUp(self):
        # A temp cache per test: repeated runs of the suite must hit the fake
        # API, never a leftover on-disk entry from the previous run.
        self._cache_dir = tempfile.TemporaryDirectory()
        self._cache_env = patch.dict("os.environ",
                                     {"API_CACHE_FILE": str(Path(self._cache_dir.name) / "c.json")})
        self._cache_env.start()
        self.addCleanup(self._cache_env.stop)
        self.addCleanup(self._cache_dir.cleanup)

    def test_client_sends_chat_messages_and_parses_five_scores(self):
        result = analyze("دوست دارم تجربه‌های جدید را امتحان کنم و با دیگران همکاری کنم.",
                         api_key="fake-key", model="fake-model", base_url=self.base_url)
        self.assertEqual(result["openness"], 0.7)
        self.assertEqual(result["confidence"], 0.55)
        self.assertEqual(FakeAPI.received["model"], "fake-model")
        self.assertEqual(FakeAPI.received["messages"][1]["role"], "user")

    def test_requests_are_greedy_so_the_same_text_scores_the_same(self):
        analyze("دوست دارم تجربه‌های جدید را امتحان کنم و با دیگران همکاری کنم.",
                api_key="fake-key", model="fake-model", base_url=self.base_url)
        self.assertEqual(FakeAPI.received["temperature"], 0)

    def test_web_returns_big_five_mode(self):
        app = ThreadingHTTPServer(("127.0.0.1", 0), AppHandler)
        thread = threading.Thread(target=app.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{app.server_address[1]}/api/predict"
            body = json.dumps({"mode": "big_five_llm",
                               "text": "برای یادگیری چیزهای تازه وقت می‌گذارم و از بحث گروهی لذت می‌برم."},
                              ensure_ascii=False).encode()
            with tempfile.TemporaryDirectory() as empty_models, \
                 patch("personality_llm.web.server.MODEL_DIR", Path(empty_models)), \
                 patch.dict("os.environ", {"GAPGPT_API_KEY": "fake-key", "GAPGPT_MODEL": "fake-model",
                                           "GAPGPT_BASE_URL": self.base_url}):
                with urlopen(Request(url, data=body, headers={"Content-Type": "application/json"})) as response:
                    result = json.load(response)
            self.assertEqual(result["mode"], "big_five_llm")
            self.assertEqual(len(result["scores"]), 5)
            self.assertEqual(result["scores"][0]["score"], 70.0)
        finally:
            app.shutdown()
            app.server_close()
            thread.join()

    def test_missing_configuration_is_explicit(self):
        with patch("personality_llm.gapgpt.settings", return_value={
            "GAPGPT_API_KEY": "", "GAPGPT_MODEL": "", "GAPGPT_BASE_URL": ""}):
            with self.assertRaisesRegex(GapGPTError, "کلید"):
                analyze("این متن نمونه برای بررسی رفتار تنظیمات سرویس است.")

    def test_transient_http_errors_are_retried(self):
        import io
        from unittest import mock
        from urllib.error import HTTPError
        from personality_llm import gapgpt
        good = mock.MagicMock()
        good.__enter__.return_value = io.BytesIO(json.dumps(
            {"choices": [{"message": {"content": "ok"}}]}).encode())
        failure = HTTPError("http://x", 503, "down", {}, None)
        with mock.patch.object(gapgpt, "urlopen", side_effect=[failure, good]) as opener, \
             mock.patch.object(gapgpt.time, "sleep"):
            reply = gapgpt._complete([], api_key="k", model="m", base_url="https://x")
        self.assertEqual(reply, "ok")
        self.assertEqual(opener.call_count, 2)

    def test_auth_errors_are_not_retried_and_are_explained(self):
        from unittest import mock
        from urllib.error import HTTPError
        from personality_llm import gapgpt
        failure = HTTPError("http://x", 401, "no", {}, None)
        with mock.patch.object(gapgpt, "urlopen", side_effect=failure) as opener, \
             mock.patch.object(gapgpt.time, "sleep"):
            with self.assertRaisesRegex(GapGPTError, "کلید API"):
                gapgpt._complete([], api_key="k", model="m", base_url="https://x")
        self.assertEqual(opener.call_count, 1)

    def test_translation_is_cached(self):
        from unittest import mock
        from personality_llm import gapgpt
        gapgpt._translation.cache_clear()
        with tempfile.TemporaryDirectory() as folder, \
             patch.dict("os.environ", {"API_CACHE_FILE": str(Path(folder) / "cache.json")}), \
             mock.patch.object(gapgpt, "_complete", return_value=" hello ") as complete:
            first = gapgpt.translate_to_english("سلام دنیا، این یک متن است", api_key="k", model="m", base_url="https://x")
            second = gapgpt.translate_to_english("سلام دنیا، این یک متن است", api_key="k", model="m", base_url="https://x")
        self.assertEqual((first, second), ("hello", "hello"))
        self.assertEqual(complete.call_count, 1)

    def test_analysis_hits_the_disk_cache_on_the_second_run(self):
        from unittest import mock
        from personality_llm import gapgpt
        reply = {"openness": 0.7, "conscientiousness": 0.6, "extraversion": 0.4,
                 "agreeableness": 0.8, "neuroticism": 0.3, "confidence": 0.5}
        text = "برای یادگیری چیزهای تازه وقت می‌گذارم و از بحث گروهی لذت می‌برم."
        with tempfile.TemporaryDirectory() as folder, \
             patch.dict("os.environ", {"API_CACHE_FILE": str(Path(folder) / "cache.json")}), \
             mock.patch.object(gapgpt, "_complete_json", return_value=reply) as call:
            first = gapgpt.analyze(text, api_key="k", model="m", base_url="https://x")
            second = gapgpt.analyze(text, api_key="k", model="m", base_url="https://x")
        self.assertEqual(first, reply)
        self.assertEqual(second, reply)
        self.assertEqual(call.call_count, 1)

    def test_cache_can_be_disabled(self):
        from unittest import mock
        from personality_llm import gapgpt
        reply = {"openness": 0.7, "conscientiousness": 0.6, "extraversion": 0.4,
                 "agreeableness": 0.8, "neuroticism": 0.3, "confidence": 0.5}
        text = "برای یادگیری چیزهای تازه وقت می‌گذارم و از بحث گروهی لذت می‌برم."
        with tempfile.TemporaryDirectory() as folder, \
             patch.dict("os.environ", {"API_CACHE_FILE": str(Path(folder) / "cache.json"),
                                       "API_CACHE": "0"}), \
             mock.patch.object(gapgpt, "_complete_json", return_value=reply) as call:
            gapgpt.analyze(text, api_key="k", model="m", base_url="https://x")
            gapgpt.analyze(text, api_key="k", model="m", base_url="https://x")
        self.assertEqual(call.call_count, 2)

    def test_unparseable_reply_is_retried_once(self):
        from unittest import mock
        from personality_llm import gapgpt
        good = json.dumps({"openness": 0.7, "conscientiousness": 0.6, "extraversion": 0.4,
                           "agreeableness": 0.8, "neuroticism": 0.3, "confidence": 0.5})
        with mock.patch.object(gapgpt, "_complete", side_effect=["گمان می‌کنم باز است.", good]) as complete, \
             mock.patch.object(gapgpt.time, "sleep"):
            result = gapgpt._complete_json([], api_key="k", model="m", base_url="https://x")
        self.assertEqual(result["openness"], 0.7)
        self.assertEqual(complete.call_count, 2)

    def test_two_bad_replies_give_up_with_a_clear_error(self):
        from unittest import mock
        from personality_llm import gapgpt
        bad = json.dumps({"openness": 1.4, "conscientiousness": 0.6, "extraversion": 0.4,
                          "agreeableness": 0.8, "neuroticism": 0.3, "confidence": 0.5})
        with mock.patch.object(gapgpt, "_complete", return_value=bad) as complete, \
             mock.patch.object(gapgpt.time, "sleep"):
            with self.assertRaisesRegex(GapGPTError, "صفر و یک"):
                gapgpt._complete_json([], api_key="k", model="m", base_url="https://x")
        self.assertEqual(complete.call_count, 2)

    def test_pseudo_label_command_redacts_contact_before_sending(self):
        FakeAPI.confidence = 0.9
        try:
            with tempfile.TemporaryDirectory(prefix="personality_api_test_") as folder:
                cache = Path(folder) / "cache.json"
                source, output = Path(folder) / "input.json", Path(folder) / "pseudo.csv"
                source.write_text(json.dumps([["عنوان", "درباره همکاری در پروژه گروهی تجربه دارم. "
                                               "برای هماهنگی با شماره 09123456789 تماس بگیرید. "
                                               "می‌خواهم روش‌های نو را یاد بگیرم و بررسی کنم."]],
                                             ensure_ascii=False), encoding="utf-8")
                env = {**os.environ, "API_CACHE_FILE": str(cache),
                       "GAPGPT_API_KEY": "fake-key", "GAPGPT_MODEL": "fake-model",
                       "GAPGPT_BASE_URL": self.base_url}
                command = [sys.executable, "-m", "personality_llm.training.pseudo_label",
                           "--input", str(source), "--output", str(output), "--limit", "1"]
                run = subprocess.run(command, capture_output=True, text=True, env=env)
                self.assertEqual(run.returncode, 0, run.stderr)
                with output.open(encoding="utf-8", newline="") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 1)
                self.assertNotIn("09123456789", FakeAPI.received["messages"][1]["content"])
        finally:
            FakeAPI.confidence = 0.55


if __name__ == "__main__":
    unittest.main()
