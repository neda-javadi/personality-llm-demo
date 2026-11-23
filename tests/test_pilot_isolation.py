import csv
import json
import unittest

from personality_llm.config import PROJECT_ROOT

PROCESSED = PROJECT_ROOT / "data" / "processed"
LABELED = PROCESSED / "bigfive_labeled.csv"
MIN_FRAGMENT = 40


def read_texts(path, column="text"):
    with path.open(encoding="utf-8", newline="") as file:
        return [row[column] for row in csv.DictReader(file)]


def shares_text(pilot_text, other_text):
    if not other_text.strip():
        return False
    return pilot_text in other_text or other_text in pilot_text or any(
        fragment in other_text for fragment in (pilot_text[start:start + MIN_FRAGMENT]
                                                for start in range(0, max(len(pilot_text) - MIN_FRAGMENT, 1), 20))
        if len(fragment) == MIN_FRAGMENT)


@unittest.skipUnless(LABELED.is_file(), "pilot export is not present")
class PilotIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = [text for text in read_texts(LABELED) if text.strip()]

    def test_overlap_detector_catches_a_leaked_fragment(self):
        sample = "الف" * 30 + "ب" * 30 + "ج" * 30
        self.assertTrue(shares_text(sample, "متن دیگر " + sample[10:70] + " ادامه"))
        self.assertFalse(shares_text(sample, "کاملاً متفاوت و بی‌ارتباط با نمونهٔ پایلوت"))

    def test_pilot_text_is_not_in_pseudo_labels_or_review_file(self):
        for name in ("pseudo_bigfive.csv", "pseudo_bigfive_review.csv"):
            path = PROCESSED / name
            if not path.is_file():
                continue
            for other in read_texts(path):
                for pilot_text in self.pilot:
                    self.assertFalse(shares_text(pilot_text, other), name)

    def test_calibration_file_holds_no_pilot_text(self):
        path = PROJECT_ROOT / "models" / "llm_calibration.json"
        if not path.is_file():
            self.skipTest("calibration file is not present")
        content = json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False)
        for pilot_text in self.pilot:
            self.assertFalse(shares_text(pilot_text, content))
