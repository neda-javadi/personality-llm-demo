"""The public reference import must retain genuine questionnaire labels."""

import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from personality_llm.training.import_sentances1 import prepare_rows


class ReferenceImportTests(unittest.TestCase):
    def test_imports_only_big_five_survey_and_normalizes_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "SENTANCES1.zip"
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(["S1", "S2", "S3", "S4", "S5", "S6",
                             "EX", "NR", "OP", "AG", "CN"])
            writer.writerow(["Creative ideas", "I enjoy learning", "", "", "", "",
                             "1", "2", "5", "3", "4"])
            writer.writerow(["Creative ideas", "I enjoy learning", "", "", "", "",
                             "1", "2", "5", "3", "4"])
            writer.writerow(["A different person", "", "", "", "", "",
                             "", "2", "5", "3", "4"])
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("SENTANCES1/data1.csv", buffer.getvalue())
                archive.writestr("SENTANCES1/data2.csv", "not Big Five data")
            rows, audit = prepare_rows(source, min_chars=12)
            self.assertEqual(list(rows), [
                ("Creative ideas. I enjoy learning", (1.0, 0.75, 0.0, 0.5, 0.25))
            ])
            self.assertEqual(audit["source_rows"], 3)
            self.assertEqual(audit["output_rows"], 1)
            self.assertEqual(audit["invalid_score"], 1)


if __name__ == "__main__":
    unittest.main()
