"""Scoring forecast folders against observations and the hub's models."""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .calendar import season_label
from .data import all_observations

Task = tuple[date, str, int]  # (reference_date, location, horizon)


def read_forecasts(folder: Path, season: str) -> dict[Task, float]:
    forecasts = {}
    for path in sorted(folder.glob("*.csv")):
        with open(path, encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                reference = date.fromisoformat(row["reference_date"])
                if row["output_type"] == "mean" and season_label(reference) == season:
                    forecasts[(reference, row["location"], int(row["horizon"]))] = float(row["value"])
    return forecasts


def _target_day(task: Task) -> date:
    reference, _, horizon = task
    return reference + timedelta(weeks=horizon)


def _phase(observed, location, day):
    prev = observed.get((location, day - timedelta(weeks=1)))
    nxt = observed.get((location, day + timedelta(weeks=1)))
    cur = observed[(location, day)]
    if prev is None or nxt is None or np.isnan(prev) or np.isnan(nxt):
        return "other"
    if cur >= prev and cur >= nxt:
        return "peak/turn"
    growth = np.log1p(cur) - np.log1p(prev)
    return "growth" if growth > 0.15 else "decline" if growth < -0.15 else "flat"


def score(hub_root: Path, candidate_folders: list[Path], season: str) -> str:
    """Text report comparing candidate folders with the hub's participant models."""
    observed = {k: v for k, v in all_observations(hub_root).items() if not np.isnan(v)}
    candidates = {p.name: read_forecasts(p, season) for p in candidate_folders}
    hub_models = {
        p.name: read_forecasts(p, season)
        for p in sorted((hub_root / "model-output").iterdir())
        if p.is_dir() and not p.name.startswith(("hubdemo", "hub-"))
    }
    hub_models = {name: f for name, f in hub_models.items() if f}

    tasks = sorted(
        task for task in set.intersection(*(set(f) for f in candidates.values()))
        if (task[1], _target_day(task)) in observed
    )
    if not tasks:
        return f"No scored forecasts for season {season}"
    y = np.array([observed[(t[1], _target_day(t))] for t in tasks])
    horizon = np.array([t[2] for t in tasks])
    persistence = np.array([observed.get((t[1], t[0] - timedelta(days=7)), np.nan) for t in tasks])

    full = {name: f for name, f in hub_models.items() if all(t in f for t in tasks)}
    partial = {name: f for name, f in hub_models.items() if name not in full}
    pred = {**{n: np.array([f[t] for t in tasks]) for n, f in {**full, **candidates}.items()}}
    pred["persistence"] = persistence
    base = np.nanmean(np.abs(persistence - y))

    lines = [f"Season {season}: {len(tasks)} scored forecasts covered by every candidate", ""]
    lines.append(f"{'model':28s} {'MAE':>7s} {'rel':>5s} {'bias':>7s}   by horizon 0..3")
    for name in sorted(pred, key=lambda n: np.nanmean(np.abs(pred[n] - y))):
        err = pred[name] - y
        by_h = " ".join(
            f"{np.nanmean(np.abs(err[horizon == h])):6.1f}" if (horizon == h).any() else "     -"
            for h in range(4)
        )
        mark = " <-" if name in candidates else ""
        lines.append(
            f"{name:28s} {np.nanmean(np.abs(err)):7.1f} {np.nanmean(np.abs(err)) / base:5.2f} "
            f"{np.nanmean(err):7.1f}   {by_h}{mark}"
        )

    if partial:
        lines += ["", "Hub models without full coverage, compared on the forecasts they share:"]
        header = f"{'model':28s} {'n':>4s} {'its MAE':>8s}" + "".join(f"{c[:14]:>16s}" for c in candidates)
        lines.append(header)
        for name, f in partial.items():
            shared = [i for i, t in enumerate(tasks) if t in f]
            if not shared:
                continue
            own = np.mean([abs(f[tasks[i]] - y[i]) for i in shared])
            cand = "".join(f"{np.mean(np.abs(pred[c][shared] - y[shared])):16.1f}" for c in candidates)
            lines.append(f"{name:28s} {len(shared):4d} {own:8.1f}{cand}")

    if len(full) >= 2:
        log_err = {n: np.log1p(p) - np.log1p(y) for n, p in pred.items() if n != "persistence"}
        lines += ["", "Correlation of log-scale errors with the hub models:"]
        lines.append(" " * 28 + "".join(f"{n.split('-')[0][:10]:>11s}" for n in full))
        for c in candidates:
            cells = "".join(f"{np.corrcoef(log_err[c], log_err[n])[0, 1]:11.2f}" for n in full)
            lines.append(f"{c:28s}{cells}")
        stack = np.vstack([pred[n] for n in full])
        median = np.median(stack, axis=0)
        lines += ["", f"Median of the {len(full)} hub models: MAE {np.abs(median - y).mean():.1f}"]
        for c in candidates:
            joined = np.median(np.vstack([stack, pred[c]]), axis=0)
            lines.append(f"  with {c:24s} MAE {np.abs(joined - y).mean():.1f}")

    phases = np.array([_phase(observed, t[1], _target_day(t)) for t in tasks])
    names = list(full) + list(candidates)
    lines += ["", "MAE by epidemic phase of the target week:"]
    lines.append(f"{'phase':10s} {'n':>4s}" + "".join(f"{n[:11]:>12s}" for n in names))
    for ph in ("growth", "peak/turn", "decline", "flat"):
        sel = phases == ph
        if sel.any():
            lines.append(
                f"{ph:10s} {sel.sum():4d}"
                + "".join(f"{np.abs(pred[n] - y)[sel].mean():12.0f}" for n in names)
            )
    return "\n".join(lines)
