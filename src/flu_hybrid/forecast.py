"""Producing hub forecast files."""

from __future__ import annotations

import csv
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .calendar import season_label
from .data import LOCATIONS, N_HORIZONS, build_windows, history_for_round
from .model import Ensemble

TARGET = "weekly incident influenza cases"
COLUMNS = ("reference_date", "target", "horizon", "location", "output_type", "output_type_id", "value")
MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_+]{1,16}-[A-Za-z0-9_+]{1,16}$")
PACKAGED_WEIGHTS = Path(__file__).resolve().parent / "weights"


def weights_for(reference_date: date, weights_root: Path = PACKAGED_WEIGHTS) -> Path:
    """Weights trained for the season of the round, e.g. weights/2026-27."""
    folder = weights_root / season_label(reference_date)
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(
            f"No trained weights for season {season_label(reference_date)} in {weights_root}. "
            "Train them with: flu-hybrid train --cutoff <Sunday of ISO week 39>"
        )
    return folder


def forecast_round(ensemble: Ensemble, hub_root: Path, reference_date: date) -> np.ndarray:
    """Expected weekly cases [location, horizon] for one forecast round."""
    if reference_date.weekday() != 6:
        raise ValueError(f"reference_date {reference_date} is not a Sunday")
    dates, series = history_for_round(hub_root, reference_date)
    batch = build_windows(dates, series, [len(dates) - 1], with_targets=False)
    values = ensemble.predict(batch)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"Invalid forecast values for {reference_date}: {values}")
    return values


def write_submission(path: Path, reference_date: date, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for loc_index, location in enumerate(LOCATIONS):
            for horizon in range(N_HORIZONS):
                writer.writerow([
                    reference_date.isoformat(), TARGET, horizon, location, "mean", "",
                    f"{values[loc_index, horizon]:.2f}",
                ])


def submission_path(folder: Path, reference_date: date, model_id: str) -> Path:
    return folder / f"{reference_date.isoformat()}-{model_id}.csv"


def check_model_id(model_id: str) -> str:
    if not MODEL_ID_PATTERN.fullmatch(model_id):
        raise ValueError(
            f"model_id {model_id!r} must be <team_abbr>-<model_abbr>, each 1-16 of A-Z a-z 0-9 _ +"
        )
    return model_id


def sundays(start: date, end: date) -> list[date]:
    if start.weekday() != 6:
        raise ValueError(f"{start} is not a Sunday")
    return [start + timedelta(weeks=i) for i in range((end - start).days // 7 + 1)]
