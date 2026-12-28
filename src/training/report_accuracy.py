"""
Accuracy of every price model on the same days: artifacts/accuracy.json.

    python src/training/report_accuracy.py

All candidates and the two previous LSTMs were compared by walk-forward validation on 2015 to 2023,
so that is the only period on which all of them can be scored side by side. The forecasts were stored when the
comparison was run; this script trains nothing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from config import ARTIFACT_DIR  # noqa: E402
from forecasting.metrics import point_metrics  # noqa: E402
from forecasting.protocol import DEV_END, FOLDS, WORK_DIR, load_dataset  # noqa: E402
from forecasting.shortterm import MEMBERS, stack_weights  # noqa: E402
from report_short import KEY_HORIZONS, NAMES, clean  # noqa: E402


NAMES = {**NAMES, "v3_lstm": "LSTM + pattern matching", "v3_hybrid": "Risk-aware LSTM"}


def main():
    data = load_dataset()
    stored = {p.stem[4:]: np.load(p) for p in WORK_DIR.glob("oof_*.npz")}
    origins = stored["ridge"]["origins"]
    paths = {}
    for name, z in stored.items():
        assert np.array_equal(z["origins"], origins), f"{name} was scored on other days"
        paths[name] = np.broadcast_to(z["log_path"], (len(origins), 30)).astype(float)
    previous = [np.load(WORK_DIR / f"fold_v3_{k}.npz") for k in range(len(FOLDS))]
    assert np.array_equal(np.concatenate([z["origins"] for z in previous]), origins), "the previous LSTMs were scored on other days"
    paths.update({name: np.concatenate([z[name] for z in previous]).astype(float) for name in ("v3_lstm", "v3_hybrid")})
    # The blend is scored on each period with weights learned from the other three.
    fold = np.concatenate([[i] * len(data.fold_indices(a, b)[1]) for i, (a, b) in enumerate(FOLDS)])
    scale, target = data.scale[origins], data.targets[origins]
    blend = np.zeros_like(target)
    for k in range(len(FOLDS)):
        away = fold != k
        w = stack_weights({n: paths[n][away] / scale[away] for n in MEMBERS}, target[away])
        blend[~away] = sum(w[n] * paths[n][~away] for n in MEMBERS)
    paths.update(ensemble=blend, random_walk=np.zeros_like(target))

    price, moves = data.price[origins], data.log_moves[origins]
    # No outcome after DEV_END is used: those days belong to the final test.
    last = data.position(DEV_END)
    models = []
    for name, path in paths.items():
        scores = {}
        for h in KEY_HORIZONS:
            known = origins + h <= last
            scores[h] = point_metrics((price * np.exp(moves[:, h - 1]))[known], (price * np.exp(path[:, h - 1]))[known], price[known])
        models.append({"key": name, "model": NAMES.get(name, name), "scores": scores})
    models.sort(key=lambda m: m["scores"][30]["rmse"])
    up = {h: float(np.mean(moves[origins + h <= last, h - 1] > 0) * 100) for h in KEY_HORIZONS}
    report = {"period": [FOLDS[0][0], DEV_END], "days": int(len(origins)), "always_up": up, "models": models}
    (ARTIFACT_DIR / "accuracy.json").write_text(json.dumps(clean(report)), encoding="utf-8")
    for m in models:
        print(f"{m['model']:24s}", *(f"{h}d {m['scores'][h]['mape']:6.2f}% {m['scores'][h]['rmse']:6.2f} {m['scores'][h]['direction'] or 0:5.1f}" for h in KEY_HORIZONS), sep="  ")
    print(report["days"], up)


if __name__ == "__main__":
    main()
