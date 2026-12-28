"""Freezes the training panel so every experiment is reproducible. Run after a market download."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT  # noqa: E402
from features import build_features, build_panel, stationarity  # noqa: E402
from market_data import load_gpr, load_long_history, load_market_data  # noqa: E402

TRAINING_DIR = ROOT / "data" / "training"

if __name__ == "__main__":
    data = load_market_data(offline="--offline" in sys.argv)
    panel = build_panel(data["frames"], load_gpr())
    features = build_features(panel)
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(TRAINING_DIR / "panel.parquet")
    features.to_parquet(TRAINING_DIR / "features.parquet")
    long_history = load_long_history(data["wti"]["Price"])
    long_history.to_parquet(TRAINING_DIR / "long_history.parquet")
    (TRAINING_DIR / "meta.json").write_text(json.dumps({
        "rows": len(panel), "first": str(panel.index[0].date()), "last": str(panel.index[-1].date()),
        "long_first": str(long_history.index[0].date()), "quality": data["quality"],
        "stationarity": {"WTI price": stationarity(panel["close"]),
                         "WTI daily log return": stationarity(__import__("numpy").log(panel["close"]).diff())},
    }, indent=1), encoding="utf-8")
    print(features.tail(3).T.round(3).to_string())
    print(features.loc["2008-06":].isna().sum().loc[lambda s: s > 0])
    print((TRAINING_DIR / "meta.json").read_text()[-700:])
