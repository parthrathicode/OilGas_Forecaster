"""Fits the released models on all available data and stores them in artifacts/models."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import torch  # noqa: E402

from config import ARTIFACT_DIR  # noqa: E402
from final_short import development_weights  # noqa: E402
from forecasting.longterm import HORIZONS, LongTermEngine, MonthlyDataset  # noqa: E402
from forecasting.protocol import HORIZON, TRAIN_START, TRAINING_DIR, load_dataset  # noqa: E402
from forecasting.shortterm import ShortTermEngine  # noqa: E402
from report_long import real_time_v4  # noqa: E402

if __name__ == "__main__":
    torch.set_num_threads(6)
    started, folder = time.time(), ARTIFACT_DIR / "models"
    folder.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    rows = np.arange(data.position(TRAIN_START), len(data.price) - HORIZON)
    engine = ShortTermEngine(development_weights(data)).fit(data, rows)
    pickle.dump(engine, open(folder / "short_term.pkl", "wb"))
    monthly = MonthlyDataset(pd.read_parquet(TRAINING_DIR / "long_history.parquet"))
    pred = real_time_v4()
    long_engine = LongTermEngine().fit(monthly, {h: monthly.targets[h] - pred[:, j] for j, h in enumerate(HORIZONS)})
    pickle.dump(long_engine, open(folder / "long_term.pkl", "wb"))
    (folder / "manifest.json").write_text(json.dumps({
        "version": "4.0", "trained_on": time.strftime("%Y-%m-%d"), "short_term": engine.info,
        "long_term": {"trained_to": long_engine.trained_to, "origins": len(monthly.origins)}}, indent=1), encoding="utf-8")
    last = len(data.price) - 1
    q = engine.quantile_paths(data, [last], [0.025, 0.1, 0.5, 0.9, 0.975], engine.centre(engine.member_paths(data, [last])))[0]
    print("spot", data.price[last], "day 1/7/30 quantiles", np.round(data.price[last] * np.exp(q[[0, 6, 29]]), 1).tolist())
    print(long_engine.predict(monthly.features.iloc[-1].to_numpy(), data.price[last], data.dates[last]).iloc[[0, 5, 11, 23, 35]].round(1))
    print({p.name: round(p.stat().st_size / 1e6, 2) for p in folder.iterdir()}, f"{time.time() - started:.0f}s")
