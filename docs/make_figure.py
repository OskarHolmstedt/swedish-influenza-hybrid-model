"""Figure for the model note: Sweden, observed cases and forecasts.

    python docs/make_figure.py HUB_ROOT BACKTEST_FOLDER LIVE_FOLDER docs/forecasts-se.pdf

Needs matplotlib, which the model itself does not.
"""

import csv
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flu_hybrid.data import all_observations  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
ONE_WEEK, THREE_WEEKS = "#257de0", "#f47230"


def forecasts(folder: Path, horizon: int) -> dict[date, float]:
    out = {}
    for path in folder.glob("*.csv"):
        with open(path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["location"] == "SE" and int(row["horizon"]) == horizon:
                    target = date.fromisoformat(row["reference_date"]) + timedelta(weeks=horizon)
                    out[target] = float(row["value"])
    return out


def panel(ax, title, observed, one, three, start, end, label_lines):
    weeks = sorted(d for d in observed if start <= d <= end)
    ax.plot(weeks, [observed[d] for d in weeks], color=INK, lw=1.4, marker="o", ms=2.6,
            label="Observed", zorder=3)
    for series, color, style, name in ((one, ONE_WEEK, "-", "Horizon 0"),
                                       (three, THREE_WEEKS, "--", "Horizon 3")):
        days = sorted(d for d in series if start <= d <= end and d in observed)
        ax.plot(days, [series[d] for d in days], color=color, lw=1.4, ls=style, label=name)
        if label_lines:
            ax.annotate(name, (days[-1], series[days[-1]]), xytext=(4, 0),
                        textcoords="offset points", fontsize=7, color=INK, va="center")
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


def main(hub_root, backtest, live, output):
    observed = {d: v for (loc, d), v in all_observations(Path(hub_root)).items() if loc == "SE" and v == v}
    one = {**forecasts(Path(backtest), 0), **forecasts(Path(live), 0)}
    three = {**forecasts(Path(backtest), 3), **forecasts(Path(live), 3)}
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.35), sharey=True,
                             gridspec_kw={"width_ratios": [3.3, 1.35]})
    panel(axes[0], "2025/26 retrospective backtest", observed, one, three,
          date(2025, 10, 5), date(2026, 5, 31), label_lines=False)
    panel(axes[1], "2026/27 rounds so far", observed, one, three,
          date(2026, 10, 4), date(2026, 12, 6), label_lines=False)
    axes[0].set_ylabel("Weekly cases, Sweden", fontsize=7.5, color=INK)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(output)


if __name__ == "__main__":
    main(*sys.argv[1:5])
