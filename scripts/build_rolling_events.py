"""Milestone 4: rolling PCA and event analysis.

Writes:
    outputs/rolling_explained.png, outputs/rolling_loadings_heatmap.png, outputs/rolling_pca.csv
    outputs/event_impact.png, outputs/event_impact.csv, outputs/event_impact.txt
Needs data/events/*.csv (built by scripts/build_events.py from official sources).
"""

from __future__ import annotations

import sys

import pandas as pd

from ycpca.config import EVENTS_DIR, OUTPUTS_DIR, load_config
from ycpca.data import DataError, load_processed
from ycpca.events import align, event_impact, load_events
from ycpca.pca import fit_pca, scores, window
from ycpca.plots import plot_event_impact, plot_rolling_explained, plot_rolling_loadings_heatmap
from ycpca.rolling import rolling_pca


def main() -> int:
    cfg = load_config()
    try:
        yields, changes = load_processed()
    except DataError as exc:
        print(f"DATA ERROR: {exc}", file=sys.stderr)
        return 1
    OUTPUTS_DIR.mkdir(exist_ok=True)

    # --- Rolling PCA -------------------------------------------------------
    roll = rolling_pca(
        changes,
        cfg["rolling"]["window_days"],
        cfg["rolling"]["step_days"],
        cfg["pca"]["n_factors"],
        cfg["pca"]["matrix"],
    )
    table = pd.concat(
        [roll.explained.add_suffix("_explained"), roll.stability.add_suffix("_stability")]
        + [roll.loadings[pc].add_prefix(f"{pc}_") for pc in roll.loadings],
        axis=1,
    )
    table.index.name = "window_end"
    table.to_csv(OUTPUTS_DIR / "rolling_pca.csv", float_format="%.4f")
    plot_rolling_explained(roll, yields)
    plot_rolling_loadings_heatmap(roll, "PC2")

    # --- Events ------------------------------------------------------------
    if not all(
        (EVENTS_DIR / f).exists() for f in ("fomc_dates.csv", "cpi_dates.csv", "jobs_dates.csv")
    ):
        print("Event calendars missing: run scripts/build_events.py first.", file=sys.stderr)
        return 1
    events = load_events()
    lines = []
    for name, dates in events.items():
        in_range = dates[(dates >= changes.index[0]) & (dates <= changes.index[-1])]
        on, off = align(in_range, changes.index)
        lines.append(
            f"{name}: {len(on)} event days in the data"
            + (
                f"; no market data that day (bond market closed): {[d.date() for d in off]}"
                if len(off)
                else ""
            )
        )

    start, end = cfg["pca"]["main_window"]
    windows = {
        f"{changes.index[0].date()} to now (full sample)": (None, None),
        f"{pd.Timestamp(start).date()} to now (main window)": (start, end),
    }
    tables = {}
    for title, (a, b) in windows.items():
        sub = window(changes, a, b)
        pca = fit_pca(sub, cfg["pca"]["matrix"])  # each window scored with its own fit
        s = scores(pca, sub, cfg["pca"]["n_factors"])
        tables[title] = event_impact(s, events).assign(window=title)
    impact = pd.concat(tables.values(), ignore_index=True)
    impact.to_csv(OUTPUTS_DIR / "event_impact.csv", index=False, float_format="%.4f")
    plot_event_impact(tables)

    show = impact[
        [
            "window",
            "event",
            "factor",
            "n_event_days",
            "mean_abs_event",
            "mean_abs_other",
            "ratio",
            "ci_low",
            "ci_high",
            "p_value",
        ]
    ].copy()
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        text = (
            "\n".join(lines)
            + "\n\n"
            + "\n\n".join(
                f"{w}\n" + g.drop(columns="window").round(3).to_string(index=False)
                for w, g in show.groupby("window", sort=False)
            )
        )
    (OUTPUTS_DIR / "event_impact.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
