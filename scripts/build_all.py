"""Run the full pipeline end to end and regenerate everything in outputs/.

Each milestone adds its step here. Event calendars are built separately
(scripts/build_events.py) because the BLS part needs a manual browser step; see that file.
Pass --refresh to force fresh downloads.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    "build_data.py",
    "build_pca.py",
    "build_attribution.py",
    "build_rolling_events.py",
    "build_hedges.py",
    "build_rv.py",
]


def main() -> int:
    refresh = ["--refresh"] if "--refresh" in sys.argv else []
    for step in STEPS:
        print(f"\n=== {step} ===")
        args = [sys.executable, str(HERE / step)] + (refresh if step == "build_data.py" else [])
        if subprocess.run(args).returncode != 0:
            print(f"Step {step} failed; stopping.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
