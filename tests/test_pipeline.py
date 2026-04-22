import csv
import tempfile
import unittest
from pathlib import Path

from pipeline import clean_text, write_submission


class PipelineTests(unittest.TestCase):
    def test_clean_text_repairs_and_removes_noise(self):
        raw = "the plastic can t feel too comfortable num_extend but i m okay"
        cleaned = clean_text(raw)
        self.assertIn("can't", cleaned)
        self.assertIn("i'm", cleaned)
        self.assertNotIn("num_extend", cleaned.lower())

    def test_write_submission_outputs_kaggle_format_and_binary_labels(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "submission.csv"
            write_submission(str(output), [1, 0, 5])

            with output.open("r", encoding="utf-8") as f:
                rows = list(csv.reader(f))

        self.assertEqual(rows[0], ["row_id", "LABEL"])
        self.assertEqual(rows[1], ["0", "1"])
        self.assertEqual(rows[2], ["1", "0"])
        # Non-zero values are normalized to positive label 1.
        self.assertEqual(rows[3], ["2", "1"])


if __name__ == "__main__":
    unittest.main()
