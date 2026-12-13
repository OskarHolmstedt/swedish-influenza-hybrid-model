import csv
import tempfile
import unittest
from datetime import date
from pathlib import Path

from flu_hybrid.cli import main
from flu_hybrid.forecast import COLUMNS

from helpers import make_hub


class ForecastCommandTest(unittest.TestCase):
    """Train a tiny ensemble on synthetic data, then run the weekly command."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.hub = make_hub(Path(cls.tmp.name) / "hub")
        cls.weights = Path(cls.tmp.name) / "weights"
        main(["train", "--hub-root", str(cls.hub), "--cutoff", "2026-09-27",
              "--out", str(cls.weights), "--epochs", "3", "--seeds", "1"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_forecast_writes_a_hub_file(self):
        main(["forecast", "2026-12-13", "team-test", "--hub-root", str(self.hub),
              "--weights", str(self.weights)])
        path = self.hub / "model-output/team-test/2026-12-13-team-test.csv"
        with open(path, encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(tuple(reader.fieldnames), COLUMNS)
            rows = list(reader)
        self.assertEqual(len(rows), 12)
        self.assertEqual({r["location"] for r in rows}, {"SE", "SE-M", "SE-O"})
        self.assertEqual(sorted({int(r["horizon"]) for r in rows}), [0, 1, 2, 3])
        self.assertTrue(all(float(r["value"]) >= 0 for r in rows))
        self.assertTrue(all(r["reference_date"] == "2026-12-13" and r["output_type"] == "mean"
                            for r in rows))

    def test_rejects_bad_model_id_and_non_sunday(self):
        with self.assertRaises(ValueError):
            main(["forecast", "2026-12-13", "not_a_valid_id", "--hub-root", str(self.hub),
                  "--weights", str(self.weights)])
        with self.assertRaises(ValueError):
            main(["forecast", "2026-12-12", "team-test", "--hub-root", str(self.hub),
                  "--weights", str(self.weights)])

    def test_packaged_weights_cover_the_live_season(self):
        from flu_hybrid.forecast import weights_for
        self.assertTrue((weights_for(date(2026, 12, 13)) / "models.pt").is_file())
        self.assertTrue((weights_for(date(2025, 10, 5)) / "models.pt").is_file())


if __name__ == "__main__":
    unittest.main()
