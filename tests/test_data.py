import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from flu_hybrid.data import (
    ENCODER_WEEKS,
    LOCATIONS,
    MissingDataError,
    build_windows,
    history_for_round,
)

from helpers import RETRO_REFERENCES, ROUND_ONLY_MARKER, make_hub, synthetic_value


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.hub = make_hub(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_retrospective_round_reads_only_its_own_file(self):
        reference = RETRO_REFERENCES[1]
        dates, series = history_for_round(self.hub, reference)
        self.assertEqual(dates[-1], reference - timedelta(days=7))
        self.assertEqual(series[-1, 0], ROUND_ONLY_MARKER)

    def test_live_round_combines_sources_and_stops_at_cutoff(self):
        reference = date(2026, 11, 15)
        dates, series = history_for_round(self.hub, reference)
        cutoff = reference - timedelta(days=7)
        self.assertEqual(dates[-1], cutoff)
        self.assertEqual(dates[0], date(2015, 7, 5))
        self.assertEqual(series[-1, 0], synthetic_value(cutoff, "SE"))
        # Weeks between the final outcomes and the live data are missing, not zero.
        gap = dates.index(date(2026, 7, 5))
        self.assertTrue(np.isnan(series[gap]).all())

    def test_missing_origin_week_is_an_error(self):
        with self.assertRaises(MissingDataError):
            history_for_round(self.hub, date(2026, 12, 20))

    def test_window_shapes(self):
        dates, series = history_for_round(self.hub, date(2026, 12, 13))
        batch = build_windows(dates, series, [len(dates) - 1], with_targets=False)
        self.assertEqual(tuple(batch["seq"].shape), (len(LOCATIONS), ENCODER_WEEKS, 6))
        self.assertEqual(tuple(batch["static"].shape), (len(LOCATIONS), 10))
        self.assertEqual(tuple(batch["cal"].shape), (len(LOCATIONS), 29, 14))


if __name__ == "__main__":
    unittest.main()
