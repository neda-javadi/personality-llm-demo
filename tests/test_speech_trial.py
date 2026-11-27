import json
import unittest
from unittest.mock import patch

from personality_llm import speech
from personality_llm.evaluation import model_trial
from personality_llm.gapgpt import GapGPTError
from personality_llm.schema import TRAITS

VOICE = {"GAPGPT_API_KEY": "stub", "GAPGPT_BASE_URL": "https://api.gapgpt.app/v1"}
CHAT = {"GAPGPT_API_KEY": "stub", "GAPGPT_MODEL": "main", "GAPGPT_BASE_URL": "https://main.example"}


def scores(agree, extra):
    values = dict.fromkeys(TRAITS, 0.5)
    return json.dumps({**values, "confidence": 0.8, "agreeableness": agree, "extraversion": extra})


class SpeechTests(unittest.TestCase):
    def test_transcription_uses_persian_and_the_chrome_recording(self):
        reply = '{"text":"سلام، من دیر نمی‌رسم."}'.encode()
        with patch.object(speech, "_send", return_value=reply) as send:
            text = speech.transcribe(b"sample-audio", "audio/webm", VOICE)
        self.assertEqual(text, "سلام، من دیر نمی‌رسم.")
        endpoint, form, headers, *_ = send.call_args.args
        self.assertEqual(endpoint, "/audio/transcriptions")
        self.assertIn(b'name="language"\r\n\r\nfa\r\n', form)
        self.assertIn(b'name="file"; filename="speech.webm"', form)
        self.assertIn(b'sample-audio', form)
        self.assertIn("multipart/form-data", headers["Content-Type"])

    def test_summary_requests_playable_wav_via_gapgpt(self):
        text = "این یک خلاصهٔ فارسی است."
        wav = b"RIFF\0\0\0\0WAVE"
        with patch.object(speech, "_send", return_value=wav) as send:
            self.assertEqual(speech.synthesize(text, VOICE), wav)
        endpoint, payload, headers, *_ = send.call_args.args
        self.assertEqual(endpoint, "/audio/speech")
        self.assertEqual(json.loads(payload), {"model": "gemini-3.8-flash-tts", "input": text,
                                               "voice": "Kore", "response_format": "wav"})
        self.assertEqual(headers["Content-Type"], "application/json")

    def test_wrong_language_and_non_audio_responses_are_errors(self):
        with patch.object(speech, "_send", side_effect=[b'{"text":"TRUE TRUE"}', b'{"error":"no audio"}']):
            with self.assertRaises(speech.SpeechError):
                speech.transcribe(b"sample-audio", "audio/webm", VOICE)
            with self.assertRaises(speech.SpeechError):
                speech.synthesize("سلام", VOICE)

    def test_gapgpt_key_is_not_sent_to_an_alternative_host(self):
        with patch.object(speech, "urlopen") as fetch:
            with self.assertRaises(speech.SpeechError):
                speech.synthesize("سلام", {**VOICE, "GAPGPT_BASE_URL": "https://not-gap.example/v1"})
        fetch.assert_not_called()

    def test_audio_uses_the_configured_gapgpt_domain(self):
        for host in ("api.gapgpt.ir", "api.gapgpt.app"):
            with self.subTest(host=host), patch.object(speech, "urlopen") as fetch:
                config = {**VOICE, "GAPGPT_BASE_URL": f"https://{host}/v1/"}
                fetch.return_value.__enter__.return_value.read.return_value = b"RIFF\0\0\0\0WAVE"
                self.assertTrue(speech.configured(config))
                speech.synthesize("سلام", config)
                self.assertEqual(fetch.call_args.args[0].full_url, f"https://{host}/v1/audio/speech")


class ModelTrialTests(unittest.TestCase):
    def test_trial_reports_both_expected_and_unexpected_behavior(self):
        with patch.object(model_trial, "_complete", side_effect=[
            scores(.55, .2), scores(.54, .31), scores(.7, .2), scores(.3, .24),
        ]) as complete:
            result = model_trial.evaluate(CHAT)
        self.assertEqual(result["kind"], "rubric")
        baseline, candidate = result["results"]
        self.assertEqual(baseline["checks"], {"agreeableness": False, "extraversion": False})
        self.assertEqual(candidate["checks"], {"agreeableness": True, "extraversion": True})
        calls = complete.call_args_list
        self.assertEqual(calls[0].args[0][1], calls[2].args[0][1])
        self.assertNotEqual(calls[0].args[0][0], calls[2].args[0][0])

    def test_external_candidate_uses_its_own_key_and_same_prompt(self):
        config = {**CHAT, "EVAL_MODEL": "other", "EVAL_BASE_URL": "https://other.example",
                  "EVAL_API_KEY": "other-key"}
        with patch.object(model_trial, "_complete", side_effect=[
            GapGPTError("failure"), scores(.7, .2), scores(.3, .24),
        ]) as complete:
            result = model_trial.evaluate(config)
        self.assertEqual(result["kind"], "model")
        self.assertFalse(result["results"][0]["available"])
        self.assertTrue(result["results"][1]["available"])
        base, candidate = complete.call_args_list[:2]
        self.assertEqual(base.args[0], candidate.args[0])
        self.assertEqual(candidate.kwargs["api_key"], "other-key")
        self.assertEqual(candidate.kwargs["base_url"], "https://other.example")
