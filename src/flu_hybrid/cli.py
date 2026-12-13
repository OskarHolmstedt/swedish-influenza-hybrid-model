"""Command-line interface: flu-hybrid <command> ...

  train          train an ensemble for a season and save its weights
  forecast       write one hub forecast file (the command the hub runs weekly)
  backtest       write the 33 retrospective 2025/26 forecast files
  forecast-range write forecast files for a range of Sundays
  holdout        train before a past season and score that season
  score          compare forecast folders with the hub's models
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .calendar import season_label
from .data import (
    LOCATIONS,
    all_observations,
    build_windows,
    read_manifest,
    to_weekly,
    training_origins,
)
from .evaluation import score
from .forecast import (
    PACKAGED_WEIGHTS,
    check_model_id,
    forecast_round,
    submission_path,
    sundays,
    weights_for,
    write_submission,
)
from .model import Ensemble, ModelConfig, TrainingConfig


def _date(text: str) -> date:
    return date.fromisoformat(text)


def _model_options(parser: argparse.ArgumentParser) -> None:
    defaults_m, defaults_t = ModelConfig(), TrainingConfig()
    parser.add_argument("--decoder", choices=["renewal", "direct"], default=defaults_m.decoder)
    parser.add_argument("--components", type=int, choices=[1, 2], default=defaults_m.components)
    parser.add_argument("--calendar", choices=["full", "season", "holidays", "none"],
                        default=defaults_m.calendar)
    parser.add_argument("--epochs", type=int, default=defaults_t.epochs)
    parser.add_argument("--seeds", type=int, default=defaults_t.seeds)
    parser.add_argument("--seed-offset", type=int, default=defaults_t.seed_offset)


def _configs(args) -> tuple[ModelConfig, TrainingConfig]:
    return (
        ModelConfig(decoder=args.decoder, components=args.components, calendar=args.calendar),
        TrainingConfig(epochs=args.epochs, seeds=args.seeds, seed_offset=args.seed_offset),
    )


def _training_cutoff(season: str) -> date:
    """Sunday of ISO week 39 before the season's first forecast round."""
    return date.fromisocalendar(int(season[:4]), 39, 7)


def _train_ensemble(hub_root: Path, cutoff: date, args) -> Ensemble:
    dates, series = to_weekly(all_observations(hub_root), cutoff)
    origins = training_origins(dates, series, cutoff)
    batch = build_windows(dates, series, origins)
    model_config, training = _configs(args)
    info = {
        "training_cutoff": cutoff.isoformat(),
        "training_windows": len(origins) * len(LOCATIONS),
        "data": "Swedish Influenza Forecast Hub retrospective and target data",
    }
    return Ensemble.train(batch, model_config, training, info)


def cmd_train(args) -> None:
    cutoff = args.cutoff or _training_cutoff(args.season)
    out = args.out or PACKAGED_WEIGHTS / args.season
    ensemble = _train_ensemble(args.hub_root, cutoff, args)
    ensemble.save(out)
    print(f"Trained on {ensemble.info['training_windows']} windows through {cutoff}; saved to {out}")


def cmd_forecast(args) -> None:
    model_id = check_model_id(args.model_id)
    weights = args.weights or weights_for(args.reference_date)
    values = forecast_round(Ensemble.load(weights), args.hub_root, args.reference_date)
    output = args.output or submission_path(
        args.hub_root / "model-output" / model_id, args.reference_date, model_id
    )
    write_submission(output, args.reference_date, values)
    print(f"Wrote {output} using weights {weights}")


def _write_rounds(hub_root: Path, references, model_id: str, out_dir: Path, weights) -> None:
    loaded: dict[Path, Ensemble] = {}
    folder = out_dir / model_id
    for reference in references:
        source = weights or weights_for(reference)
        if source not in loaded:
            loaded[source] = Ensemble.load(source)
        values = forecast_round(loaded[source], hub_root, reference)
        write_submission(submission_path(folder, reference, model_id), reference, values)
    print(f"Wrote {len(references)} rounds to {folder}")


def cmd_backtest(args) -> None:
    references = sorted(read_manifest(args.hub_root))
    _write_rounds(args.hub_root, references, check_model_id(args.model_id), args.out_dir, args.weights)


def cmd_forecast_range(args) -> None:
    references = sundays(args.start, args.end)
    _write_rounds(args.hub_root, references, check_model_id(args.model_id), args.out_dir, args.weights)


def cmd_holdout(args) -> None:
    cutoff = date.fromisocalendar(args.year, 39, 7)
    last_origin = date.fromisocalendar(args.year + 1, 19, 7)
    ensemble = _train_ensemble(args.hub_root, cutoff, args)
    dates, series = to_weekly(all_observations(args.hub_root), last_origin + timedelta(weeks=4))
    origins = [i for i, d in enumerate(dates) if cutoff <= d <= last_origin]
    batch = build_windows(dates, series, origins)
    y = batch["target"].numpy()
    pred = ensemble.predict(batch)
    persistence = np.repeat(batch["last"].numpy()[:, None], 4, axis=1)
    base = np.nanmean(np.abs(persistence - y))
    err = np.abs(pred - y)
    print(f"Season {args.year}/{(args.year + 1) % 100:02d}: {len(origins) * 3} forecasts, "
          f"model {ensemble.model_config}, seeds from {args.seed_offset}")
    for label, e in (("persistence", np.abs(persistence - y)), ("model", err)):
        by_h = " ".join(f"{np.nanmean(e[:, h]):6.1f}" for h in range(4))
        print(f"  {label:12s} MAE {np.nanmean(e):6.1f}  relative {np.nanmean(e) / base:4.2f}  "
              f"by horizon {by_h}")


def cmd_score(args) -> None:
    print(score(args.hub_root, args.folders, args.season))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="flu-hybrid", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def hub(sp):
        sp.add_argument("--hub-root", type=Path, default=Path("."),
                        help="root of a swedish_forecasting_hub checkout (default: current directory)")

    sp = sub.add_parser("train", help="train an ensemble and save its weights")
    hub(sp)
    sp.add_argument("--season", default=None, help="season label, e.g. 2026-27")
    sp.add_argument("--cutoff", type=_date, help="last data week (default: ISO week 39 before the season)")
    sp.add_argument("--out", type=Path, help="weights folder (default: packaged weights/<season>)")
    _model_options(sp)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("forecast", help="write one hub forecast file")
    sp.add_argument("reference_date", type=_date)
    sp.add_argument("model_id")
    hub(sp)
    sp.add_argument("--output", type=Path, help="default: model-output/<model_id>/<date>-<model_id>.csv")
    sp.add_argument("--weights", type=Path, help="weights folder (default: packaged, by season)")
    sp.set_defaults(func=cmd_forecast)

    sp = sub.add_parser("backtest", help="write the 33 retrospective forecast files")
    sp.add_argument("model_id")
    hub(sp)
    sp.add_argument("--out-dir", type=Path, default=Path("output/model-output"))
    sp.add_argument("--weights", type=Path, help="weights folder (default: packaged 2025-26)")
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("forecast-range", help="write forecast files for a range of Sundays")
    sp.add_argument("start", type=_date)
    sp.add_argument("end", type=_date)
    sp.add_argument("model_id")
    hub(sp)
    sp.add_argument("--out-dir", type=Path, default=Path("output/model-output"))
    sp.add_argument("--weights", type=Path, help="weights folder (default: packaged, by season)")
    sp.set_defaults(func=cmd_forecast_range)

    sp = sub.add_parser("holdout", help="train before a past season and score it")
    hub(sp)
    sp.add_argument("--year", type=int, default=2024, help="first year of the held-out season")
    _model_options(sp)
    sp.set_defaults(func=cmd_holdout)

    sp = sub.add_parser("score", help="compare forecast folders with the hub's models")
    sp.add_argument("folders", type=Path, nargs="+")
    hub(sp)
    sp.add_argument("--season", default="2025-26")
    sp.set_defaults(func=cmd_score)
    return p


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    if args.command == "train" and not (args.season or (args.cutoff and args.out)):
        sys.exit("train needs --season, or both --cutoff and --out")
    if args.command == "train" and args.season and not args.cutoff:
        args.cutoff = _training_cutoff(args.season)
    args.func(args)


if __name__ == "__main__":
    main()
