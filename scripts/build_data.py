"""Milestone 1 pipeline: download -> clean -> save -> sanity report -> charts -> cross-check.

Usage:
    python scripts/build_data.py            # uses the cache if it is under a day old
    python scripts/build_data.py --refresh  # forces fresh downloads
"""

from __future__ import annotations

import argparse
import sys

from ycpca.config import OUTPUTS_DIR, load_config
from ycpca.data import DataError, build_dataset, cross_check_fred_vs_treasury, sanity_report
from ycpca.plots import plot_2s10s, plot_levels


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="ignore the download cache")
    args = parser.parse_args()

    cfg = load_config()
    try:
        bundle = build_dataset(cfg, refresh=args.refresh)
    except DataError as exc:
        print(f"DATA ERROR: {exc}\nStopping. Nothing was filled in or guessed.", file=sys.stderr)
        return 1

    OUTPUTS_DIR.mkdir(exist_ok=True)
    report = sanity_report(bundle)

    # FRED vs Treasury cross-check on 5 random dates.
    try:
        check = cross_check_fred_vs_treasury(bundle.yields, refresh=args.refresh)
        check.to_csv(OUTPUTS_DIR / "fred_vs_treasury_check.csv", index=False)
        n_ok, n = int(check["match"].sum()), len(check)
        lines = [
            "",
            f"FRED vs Treasury cross-check: {n_ok}/{n} values match to 2 decimals "
            f"on dates {sorted({str(d) for d in check['date']})}",
        ]
        bad = check.loc[~check["match"]]
        if len(bad):
            lines.append("Mismatches:")
            lines.append(bad.to_string(index=False))
        report += "\n".join(lines)
    except DataError as exc:
        report += f"\n\nFRED vs Treasury cross-check FAILED to download: {exc}"

    (OUTPUTS_DIR / "data_report.txt").write_text(report + "\n")
    print(report)
    print("\nCharts:", plot_levels(bundle.yields), plot_2s10s(bundle.yields))
    return 0


if __name__ == "__main__":
    sys.exit(main())
