"""Reading hub data and turning it into model inputs.

Only the hub's own files are used:

* ``retrospective-data/2025-2026/rounds/*.csv``: frozen inputs for the 33
  retrospective rounds. A retrospective round reads its own file only.
* ``retrospective-data/2025-2026/final-outcomes.csv``: outcomes to June 2026.
* ``target-data/time-series.csv``: live data from ISO week 30 of 2026.

Live rounds combine all three, with later sources taking precedence. Every
forecast drops observations after the Sunday before the reference date.
"""

from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch

from .calendar import calendar_features, harmonics, season_start

LOCATIONS = ("SE", "SE-M", "SE-O")
N_HORIZONS = 4
ENCODER_WEEKS = 12
# Calendar effects act on infections; reported cases lag them by about a week.
REPORT_DELAY_DAYS = 7
COVID_START, COVID_END = date(2020, 3, 9), date(2022, 6, 30)
N_SEQ_FEATURES, N_STATIC_FEATURES = 6, 10

RETROSPECTIVE_DIR = Path("retrospective-data/2025-2026")
TARGET_DATA = Path("target-data/time-series.csv")


class MissingDataError(ValueError):
    """The observation for the forecast origin week is not available."""


def read_observations(path: Path) -> dict[tuple[str, date], float]:
    """Observations keyed by (location, week-ending Sunday); NaN if unavailable."""
    values: dict[tuple[str, date], float] = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["location"] not in LOCATIONS:
                continue
            day = date.fromisoformat(row["target_end_date"])
            available = row["status"] == "available" and row["value"].strip()
            values[(row["location"], day)] = float(row["value"]) if available else math.nan
    return values


def read_manifest(hub_root: Path) -> dict[date, Path]:
    """Retrospective reference dates mapped to their input files."""
    path = hub_root / RETROSPECTIVE_DIR / "manifest.csv"
    with open(path, encoding="utf-8") as handle:
        return {
            date.fromisoformat(row["reference_date"]): hub_root / RETROSPECTIVE_DIR / row["input_file"]
            for row in csv.DictReader(handle)
        }


def all_observations(hub_root: Path) -> dict[tuple[str, date], float]:
    """Every hub observation, later and live sources overriding older ones."""
    manifest = read_manifest(hub_root)
    sources = [
        manifest[max(manifest)],
        hub_root / RETROSPECTIVE_DIR / "final-outcomes.csv",
        hub_root / TARGET_DATA,
    ]
    merged: dict[tuple[str, date], float] = {}
    for source in sources:
        if not source.is_file():
            continue
        for key, value in read_observations(source).items():
            if key not in merged or not math.isnan(value):
                merged[key] = value
    return merged


def to_weekly(values: dict[tuple[str, date], float], cutoff: date | None = None):
    """Contiguous weekly series: (list of Sundays, array [weeks, locations])."""
    days = [day for _, day in values if cutoff is None or day <= cutoff]
    if not days:
        raise MissingDataError(f"No observations on or before {cutoff}")
    start, end = min(days), max(days)
    dates = [start + timedelta(weeks=i) for i in range((end - start).days // 7 + 1)]
    series = np.full((len(dates), len(LOCATIONS)), np.nan)
    for (location, day), value in values.items():
        if start <= day <= end:
            series[(day - start).days // 7, LOCATIONS.index(location)] = value
    return dates, series


def history_for_round(hub_root: Path, reference_date: date):
    """Weekly series a forecast for ``reference_date`` may use.

    A retrospective round reads only the input file named in the manifest; a
    live round uses every hub source. Either way the series ends at the Sunday
    before the reference date, which must be observed for all locations.
    """
    cutoff = reference_date - timedelta(days=7)
    manifest = read_manifest(hub_root)
    if reference_date in manifest:
        values = read_observations(manifest[reference_date])
    else:
        values = all_observations(hub_root)
    dates, series = to_weekly(values, cutoff)
    if dates[-1] != cutoff or np.isnan(series[-1]).any():
        missing = [loc for loc, v in zip(LOCATIONS, series[-1]) if np.isnan(v)]
        raise MissingDataError(
            f"Week ending {cutoff} is not available for every location "
            f"(latest week {dates[-1]}, missing {missing or LOCATIONS})"
        )
    return dates, series


def _filled_log(series: np.ndarray):
    logs = np.log1p(series)
    missing = np.isnan(logs)
    filled = logs.copy()
    for col in range(filled.shape[1]):
        last = 0.0
        for row in range(filled.shape[0]):
            if np.isnan(filled[row, col]):
                filled[row, col] = last
            else:
                last = filled[row, col]
    return filled, missing


def build_windows(dates, series, origins, with_targets=True):
    """Model inputs for forecast origins, given as indices of the last observed week.

    Rows are ordered origin by origin, then location by location.
    """
    logs, missing = _filled_log(series)
    seq, static, cal, last, loc_idx, targets, recon = [], [], [], [], [], [], []
    for i in origins:
        if i < ENCODER_WEEKS:
            raise ValueError("Not enough history before the forecast origin")
        origin = dates[i]
        first = max(0, i - (origin - season_start(origin)).days // 7)
        for loc in range(len(LOCATIONS)):
            seq.append([
                [
                    logs[t, loc] - logs[i, loc],
                    logs[t, loc] / 8,
                    logs[t, loc] - logs[t - 1, loc],
                    logs[t, 0] - logs[i, 0],
                    logs[t, 0] - logs[t - 1, 0],
                    float(missing[t, loc]),
                ]
                for t in range(i - ENCODER_WEEKS + 1, i + 1)
            ])
            season_logs = logs[first:i + 1, loc]
            onehot = [float(loc == j) for j in range(len(LOCATIONS))]
            static.append([
                *harmonics(origin),
                *onehot,
                (math.log1p(np.expm1(season_logs).sum()) - logs[i, loc]) / 5,
                season_logs.max() - logs[i, loc],
                logs[i, loc] / 8,
            ])
            cal.append([
                list(calendar_features(origin + timedelta(days=d - REPORT_DELAY_DAYS))) + onehot
                for d in range(N_HORIZONS * 7 + 1)
            ])
            last.append(float(np.expm1(logs[i, loc])))
            loc_idx.append(loc)
            if with_targets:
                targets.append([
                    series[i + h, loc] if i + h < len(series) else np.nan
                    for h in range(1, N_HORIZONS + 1)
                ])
                recon.append([series[i - 1, loc], series[i, loc]])
    batch = {
        "seq": torch.tensor(seq, dtype=torch.float32),
        "static": torch.tensor(static, dtype=torch.float32),
        "cal": torch.tensor(cal, dtype=torch.float32),
        "last": torch.tensor(last, dtype=torch.float32),
        "loc": torch.tensor(loc_idx, dtype=torch.long),
    }
    if with_targets:
        batch["target"] = torch.tensor(targets, dtype=torch.float32)
        batch["recon"] = torch.tensor(recon, dtype=torch.float32)
    return batch


def training_origins(dates, series, cutoff: date):
    """Origins whose four target weeks are observed by the cutoff, in season only."""
    origins = []
    for i in range(ENCODER_WEEKS + 1, len(dates) - N_HORIZONS):
        targets = [dates[i + h] for h in range(1, N_HORIZONS + 1)]
        if targets[-1] > cutoff:
            continue
        if any(COVID_START <= day <= COVID_END for day in targets):
            continue
        week = dates[i].isocalendar()[1]
        if 22 < week < 35:
            continue
        if np.isnan(series[i + 1:i + N_HORIZONS + 1]).all():
            continue
        origins.append(i)
    return origins
