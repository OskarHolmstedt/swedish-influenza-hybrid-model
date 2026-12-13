import unittest
from datetime import date

from flu_hybrid.calendar import calendar_features, easter_sunday, season_label, season_start


class CalendarTest(unittest.TestCase):
    def test_easter(self):
        self.assertEqual(easter_sunday(2024), date(2024, 3, 31))
        self.assertEqual(easter_sunday(2025), date(2025, 4, 20))
        self.assertEqual(easter_sunday(2026), date(2026, 4, 5))

    def test_holiday_flags(self):
        christmas, week7, week8, week9, easter, autumn, summer = calendar_features(date(2025, 12, 24))[4:]
        self.assertEqual(christmas, 1.0)
        self.assertEqual(calendar_features(date(2025, 12, 10))[4], 0.0)
        self.assertEqual(calendar_features(date(2026, 2, 18))[6], 1.0)  # ISO week 8
        self.assertEqual(calendar_features(date(2026, 4, 6))[8], 1.0)  # Easter Monday
        self.assertEqual(calendar_features(date(2026, 10, 28))[9], 1.0)  # ISO week 44

    def test_seasons(self):
        self.assertEqual(season_label(date(2026, 10, 4)), "2026-27")
        self.assertEqual(season_label(date(2027, 5, 16)), "2026-27")
        self.assertEqual(season_label(date(2025, 10, 5)), "2025-26")
        self.assertEqual(season_start(date(2026, 1, 10)), date.fromisocalendar(2025, 35, 7))


if __name__ == "__main__":
    unittest.main()
