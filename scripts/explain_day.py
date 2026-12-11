"""Explain any date from the command line.

    python scripts/explain_day.py 2023-03-13
    make explain DATE=2023-03-13

Reads outputs/attribution.csv (run `make attribution` first).
"""

import sys

import pandas as pd

from ycpca.attribution import explain_day
from ycpca.config import OUTPUTS_DIR


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    path = OUTPUTS_DIR / "attribution.csv"
    if not path.exists():
        print("outputs/attribution.csv not found. Run `make attribution` first.", file=sys.stderr)
        return 1
    attr = pd.read_csv(path, index_col=0, parse_dates=True)
    try:
        out = explain_day(sys.argv[1], attr)
    except KeyError as exc:
        print(exc, file=sys.stderr)
        return 1
    if "note" in out:
        print(out["note"])
    print(out["summary"])
    print(
        f"  level {out['level_bp']:+.1f} bp, slope {out['slope_bp']:+.1f} bp, "
        f"curvature {out['curvature_bp']:+.1f} bp | PCA scores: PC1 {out['pc1_score']:+.1f}, "
        f"PC2 {out['pc2_score']:+.1f}, PC3 {out['pc3_score']:+.1f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
