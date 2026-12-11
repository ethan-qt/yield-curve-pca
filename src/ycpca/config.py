"""Load project settings from config.yaml.

Concept: every number you might want to tweak (start date, window length,
thresholds) lives in one YAML file instead of being scattered through the code.
This module reads that file and gives back a plain Python dict.

Two small conveniences:
  - "latest" as an end date becomes None, meaning "use the newest data we have".
  - Dates are turned into pandas Timestamps so the rest of the code can compare them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

# Project root = two folders above this file (src/ycpca/config.py -> repo root).
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVENTS_DIR = DATA_DIR / "events"
OUTPUTS_DIR = ROOT / "outputs"


def to_date(value) -> pd.Timestamp | None:
    """Turn a config date ("2005-01-01", a date object, or "latest") into a Timestamp or None."""
    if value is None or str(value).strip().lower() == "latest":
        return None
    return pd.Timestamp(value)


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    """Read config.yaml and return it as a dict, with dates parsed."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["start_date"] = to_date(cfg["data"]["start_date"])
    cfg["data"]["end_date"] = to_date(cfg["data"]["end_date"])
    start, end = cfg["pca"]["main_window"]
    cfg["pca"]["main_window"] = [to_date(start), to_date(end)]
    return cfg
