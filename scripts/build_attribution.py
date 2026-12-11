"""Milestone 3: daily attribution for every day, plus the recent chart.

Writes outputs/attribution.csv and outputs/recent_attribution.png, and prints the latest
day's explanation. The PCA is fitted on config pca.main_window and applied to every day.
"""

from __future__ import annotations

import sys

from ycpca.attribution import compute_attribution, explain_day
from ycpca.config import OUTPUTS_DIR, load_config
from ycpca.data import DataError, load_processed
from ycpca.pca import fit_pca, window
from ycpca.plots import plot_recent_attribution


def build(cfg=None):
    cfg = cfg or load_config()
    _, changes = load_processed()
    start, end = cfg["pca"]["main_window"]
    pca = fit_pca(window(changes, start, end), cfg["pca"]["matrix"])
    k = cfg["pca"]["n_factors"]
    return compute_attribution(changes, pca, k, cfg["attribution"]["quiet_threshold_bp"]), pca


def main() -> int:
    try:
        attr, pca = build()
    except DataError as exc:
        print(f"DATA ERROR: {exc}", file=sys.stderr)
        return 1
    OUTPUTS_DIR.mkdir(exist_ok=True)
    attr.to_csv(OUTPUTS_DIR / "attribution.csv", float_format="%.4f")
    plot_recent_attribution(attr)

    print(f"PCA fitted on {pca.window_start.date()} to {pca.window_end.date()}\n")
    print("Last 5 days:")
    for d in attr.index[-5:]:
        print("  " + explain_day(d, attr)["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
