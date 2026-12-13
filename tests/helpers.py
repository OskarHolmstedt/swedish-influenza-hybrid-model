"""A small synthetic hub checkout with the same file layout as the real one."""

from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from pathlib import Path

COLUMNS = ["location", "location_name", "year", "week", "target_end_date", "value", "status"]
SCALE = {"SE": 1.0, "SE-M": 0.12, "SE-O": 0.16}
RETRO_REFERENCES = [date(2025, 10, 5), date(2025, 10, 12)]
# A value that exists only in the second round's input file, so tests can
# tell which file a forecast read.
ROUND_ONLY_MARKER = 777.0


def synthetic_value(day: date, location: str) -> float:
    week_of_season = ((day - date(2015, 8, 30)).days // 7) % 52
    peak = 1500 * math.exp(-((week_of_season - 20) ** 2) / 30)
    return round((10 + peak) * SCALE[location])


def _write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _rows(start: date, end: date, override=None):
    rows, day = [], start
    while day <= end:
        iso = day.isocalendar()
        for location in SCALE:
            value = synthetic_value(day, location)
            if override and (location, day) in override:
                value = override[(location, day)]
            rows.append({
                "location": location, "location_name": location, "year": iso[0], "week": iso[1],
                "target_end_date": day.isoformat(), "value": value, "status": "available",
            })
        day += timedelta(weeks=1)
    return rows


def make_hub(root: Path, live_end: date = date(2026, 12, 6)) -> Path:
    retro = root / "retrospective-data/2025-2026"
    first = date(2015, 7, 5)
    retro.mkdir(parents=True, exist_ok=True)
    with open(retro / "manifest.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["round_number", "reference_date", "data_cutoff", "input_file"])
        for n, reference in enumerate(RETRO_REFERENCES, start=1):
            cutoff = reference - timedelta(days=7)
            writer.writerow([n, reference, cutoff, f"rounds/{reference}.csv"])
    _write(retro / f"rounds/{RETRO_REFERENCES[0]}.csv", _rows(first, RETRO_REFERENCES[0] - timedelta(days=7)))
    marker = {("SE", RETRO_REFERENCES[1] - timedelta(days=7)): ROUND_ONLY_MARKER}
    _write(retro / f"rounds/{RETRO_REFERENCES[1]}.csv",
           _rows(first, RETRO_REFERENCES[1] - timedelta(days=7), override=marker))
    _write(retro / "final-outcomes.csv", _rows(date(2025, 10, 5), date(2026, 6, 7)))
    _write(root / "target-data/time-series.csv", _rows(date(2026, 7, 26), live_end))
    return root
