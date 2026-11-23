"""Survey scoring, consent, private storage, and participant-level training."""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from personality_llm.core import TRAITS
from personality_llm.survey import store
from personality_llm.training.fit_live_model import train


WRITING1 = "در یک پروژهٔ گروهی با مسئله‌ای دشوار روبه‌رو شدم و برای پیدا کردن راه‌حل، چند روش را بررسی کردم و با همکارانم گفت‌وگو کردم."
WRITING2 = "اخیراً شیوهٔ تازه‌ای برای برنامه‌ریزی روزانه آموختم و با تمرین پیوسته تلاش کردم آن را در فعالیت‌های معمول خود به کار بگیرم."


class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.questionnaire = store.inventory()
        self.questionnaire["approved"] = True
        self.questionnaire["approved_by"] = "supervisor test fixture"
        self.questionnaire["approved_on"] = "2026-09-25"
        self.payload = {"consent": True, "adult": True, "first_participation": True, "writing1": WRITING1,
                        "writing2": WRITING2, "questionnaire_id": store.inventory_version(self.questionnaire),
                        "answers": {str(item["id"]): 3 for item in self.questionnaire["items"]}}

    def test_scoring_respects_reverse_key_and_requires_all_items(self):
        base = store.score_answers(self.payload["answers"], self.questionnaire)
        self.assertTrue(all(score == .5 for score in base.values()))
        first = self.questionnaire["items"][0]
        self.payload["answers"][str(first["id"])] = 5
        changed = store.score_answers(self.payload["answers"], self.questionnaire)
        per_trait = sum(item["trait"] == first["trait"] for item in self.questionnaire["items"])
        step = 2 / (4 * per_trait)
        difference = -step if first["reverse"] else step
        self.assertAlmostEqual(changed[first["trait"]] - base[first["trait"]], difference)
        del self.payload["answers"][str(self.questionnaire["items"][-1]["id"])]
        with self.assertRaises(store.SurveyError):
            store.score_answers(self.payload["answers"], self.questionnaire)

    def test_submit_exports_linked_scores_and_withdraws(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"SURVEY_OPEN": "1"}):
            db, csv_path = Path(folder) / "private.sqlite3", Path(folder) / "labels.csv"
            receipt = store.submit(self.payload, db_path=db, csv_path=csv_path,
                                   questionnaire=self.questionnaire)
            with csv_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["participant_id"], receipt)
            self.assertEqual(rows[0]["questionnaire_id"], store.inventory_version(self.questionnaire))
            self.assertTrue(all(float(rows[0][key]) == .5 for key in TRAITS))
            with self.assertRaises(store.SurveyError):
                store.submit(self.payload, db_path=db, csv_path=csv_path,
                             questionnaire=self.questionnaire)
            store.withdraw(receipt, db_path=db, csv_path=csv_path)
            with csv_path.open(encoding="utf-8", newline="") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 0)

    def test_multiple_people_append_and_old_form_version_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"SURVEY_OPEN": "1"}):
            db, csv_path = Path(folder) / "private.sqlite3", Path(folder) / "labels.csv"
            first = store.submit(self.payload, db_path=db, csv_path=csv_path,
                                 questionnaire=self.questionnaire)
            second_payload = {**self.payload, "writing2": WRITING2 + " این تجربه برای فرد دیگری بوده است."}
            second = store.submit(second_payload, db_path=db, csv_path=csv_path,
                                  questionnaire=self.questionnaire)
            with csv_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual({row["participant_id"] for row in rows}, {first, second})
            stale = {**second_payload, "questionnaire_id": "outdated-version"}
            with self.assertRaisesRegex(store.SurveyError, "نسخه"):
                store.submit(stale, db_path=db, csv_path=csv_path,
                             questionnaire=self.questionnaire)
    def test_rejects_contact_details_and_draft_intake(self):
        self.payload["writing1"] += " با من در a@example.com تماس بگیرید."
        with self.assertRaisesRegex(store.SurveyError, "ایمیل"):
            store.validate(self.payload, self.questionnaire)
        self.questionnaire["approved"] = False
        with patch.dict(os.environ, {"SURVEY_OPEN": "1"}):
            with self.assertRaisesRegex(store.SurveyError, "تأیید"):
                store.submit(self.payload, questionnaire=self.questionnaire)

    def test_worse_than_baseline_model_does_not_replace_the_saved_one(self):
        class BadModel:
            def predict(self, texts):
                return np.full((len(texts), 5), 0.99)

        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "labels.csv", Path(folder) / "models"
            output.mkdir()
            (output / "bigfive.joblib").write_bytes(b"previous model")
            with source.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["participant_id", "text", *TRAITS,
                                                           "questionnaire_id"])
                writer.writeheader()
                for i in range(90):
                    text = f"{WRITING1} {WRITING2} این پاسخ متفاوت شماره {i} است."
                    writer.writerow({"participant_id": f"respondent-{i}", "text": text,
                                     **{key: .2 + (i % 6) / 10 for key in TRAITS},
                                     "questionnaire_id": "approved_form_v1"})
            with patch("personality_llm.training.fit_live_model.fit", return_value=BadModel()):
                report = train(source, output)
            self.assertEqual(report["status"], "not_better_than_baseline")
            self.assertTrue(report["kept_previous_model"])
            self.assertEqual((output / "bigfive.joblib").read_bytes(), b"previous model")
            self.assertFalse((output / "bigfive_metrics.json").exists())
            self.assertTrue((output / "bigfive_last_rejected.json").exists())

    def test_automatic_model_reserves_test_participants(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "labels.csv", Path(folder) / "models"
            with source.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["participant_id", "text", *TRAITS,
                                                           "questionnaire_id"])
                writer.writeheader()
                for i in range(90):
                    score = .2 + (i % 6) / 10
                    marker = " ".join([f"نشانه{i % 6}"] * 6)
                    text = f"{WRITING1} {WRITING2} {marker} این پاسخ شماره {i} است."
                    writer.writerow({"participant_id": f"respondent-{i}", "text": text,
                                     **{key: score for key in TRAITS},
                                     "questionnaire_id": "approved_form_v1"})
            report = train(source, output)
            self.assertEqual(report["status"], "trained")
            self.assertEqual(sum(report["counts"].values()), 90)
            self.assertTrue((output / "bigfive.joblib").exists())
            saved = json.loads((output / "bigfive_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["counts"]["test_reserved"], report["counts"]["test_reserved"])
            self.assertNotIn("test_mae", saved)


if __name__ == "__main__":
    unittest.main()
