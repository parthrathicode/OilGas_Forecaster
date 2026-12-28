"""
One-shot evaluation on the untouched test period, for v3 and v4 side by side.

    python src/training/final_short.py --part v4 | v3 | v3_crisis      (independent, run in parallel)
    python src/training/final_short.py --part v3_fold --fold 0..3      (previous LSTMs on the validation years)
    python src/training/report_short.py                                (collects them into artifacts/)
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import torch  # noqa: E402

from forecasting.protocol import FOLDS, TEST_START, WORK_DIR, load_dataset  # noqa: E402
from forecasting.shortterm import MEMBERS, ShortTermEngine, stack_weights  # noqa: E402

EVENTS = {
    "covid": ("COVID-19 demand collapse", "2020-03-06"),
    "ukraine": ("Russia invades Ukraine", "2022-02-23"),
    "opec_2023": ("OPEC+ surprise cut", "2023-03-31"),
    "hormuz_2026": ("Strait of Hormuz disruption", "2026-02-27"),
}


def development_weights(data):
    """Stack weights from out-of-fold development forecasts only."""
    stored = {name: np.load(WORK_DIR / f"oof_{name}.npz") for name in MEMBERS}
    origins = stored["ridge"]["origins"]
    scale = data.scale[origins]
    return stack_weights({n: z["log_path"] / scale for n, z in stored.items()}, data.targets[origins])


def part_v4(data):
    train, test = data.fold_indices(TEST_START, None)
    engine = ShortTermEngine(development_weights(data)).fit(data, train)
    print("stack weights", {k: round(v, 3) for k, v in engine.weights.items()})
    paths = engine.member_paths(data, test)
    in_sample = engine.member_paths(data, train[::5])
    result = {"origins": test, "paths": paths, "centre": engine.centre(paths), "scale": engine.scale(data, test),
              "engine": engine, "train_rows": train[::5], "train_paths": in_sample}
    pickle.dump(result, open(WORK_DIR / "test_v4.pkl", "wb"))


def _v3_inputs(data):
    from market_data import market_risk_index
    import pandas as pd
    from config import SNAPSHOT_DIR

    start = data.position("2010-01-01")
    ovx = pd.read_parquet(SNAPSHOT_DIR / "ovx.parquet")["close"]
    risk = market_risk_index(ovx, data.dates).to_numpy()
    return start, data.price[start:], risk[start:]


def part_v3(data):
    from forecasting.baseline_v3 import HybridPricePredictorEngine, PricePredictorEngine

    start, prices, risk = _v3_inputs(data)
    split = data.position(TEST_START) - start
    _, test = data.fold_indices(TEST_START, None)
    lstm = PricePredictorEngine().fit(prices[:split])
    hybrid = HybridPricePredictorEngine().fit(prices[:split], risk[:split])
    local = test - start
    q = hybrid.predict_quantiles(prices, local, risk)
    base = prices[local][:, None]
    pickle.dump({"origins": test, "lstm": np.log(lstm.predict_origins(prices, local) / base),
                 "hybrid": np.log(q[:, 1] / base), "hybrid_q": np.log(q / base[:, None]),
                 "histories": {"lstm": lstm.history, "hybrid": hybrid.history}}, open(WORK_DIR / "test_v3.pkl", "wb"))


def part_v3_fold(data, fold):
    """The two previous LSTMs, walk-forward on the same validation days as the other candidates."""
    from forecasting.baseline_v3 import HybridPricePredictorEngine, PricePredictorEngine

    start, prices, risk = _v3_inputs(data)
    split = data.position(FOLDS[fold][0]) - start
    _, test = data.fold_indices(*FOLDS[fold])
    local, base = test - start, data.price[test][:, None]
    lstm = PricePredictorEngine().fit(prices[:split])
    hybrid = HybridPricePredictorEngine().fit(prices[:split], risk[:split])
    np.savez_compressed(WORK_DIR / f"fold_v3_{fold}.npz", origins=test, v3_lstm=np.log(lstm.predict_origins(prices, local) / base),
                        v3_hybrid=np.log(hybrid.predict_quantiles(prices, local, risk)[:, 1] / base))


def part_v3_crisis(data):
    from forecasting.baseline_v3 import PricePredictorEngine

    start, prices, _ = _v3_inputs(data)
    out = {}
    for key, (_, last_day) in EVENTS.items():
        origin = data.position(last_day) - start
        out[key] = np.log(PricePredictorEngine().fit(prices[: origin + 1]).forecast(prices[: origin + 1]) / prices[origin])
    pickle.dump(out, open(WORK_DIR / "crisis_v3.pkl", "wb"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=["v4", "v3", "v3_fold", "v3_crisis"])
    parser.add_argument("--fold", type=int, choices=range(len(FOLDS)))
    started, dataset = time.time(), load_dataset()
    args = parser.parse_args()
    part = args.part
    torch.set_num_threads(2 if part == "v3_fold" else 4)
    globals()[f"part_{part}"](dataset, *([args.fold] if part == "v3_fold" else []))
    print(f"{part} done in {time.time() - started:.0f}s")
