"""
Optuna search for the quantile network, on development folds only.

    python src/training/tune_quantile_net.py --seconds 55     (run several copies to share the work)

Trials are stored in artifacts/work/optuna.log, so parallel workers cooperate and the search can resume.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from density_candidates import FOLDS, fit_quantile_net, load_dataset, pinball_table, torch  # noqa: E402

import optuna  # noqa: E402
from optuna.storages import JournalStorage  # noqa: E402
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock  # noqa: E402

from forecasting.protocol import WORK_DIR  # noqa: E402

STUDY = "quantile_net_v4"


def storage():
    path = str(WORK_DIR / "optuna.log")
    return JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=55)
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(2)
    data = load_dataset()
    folds = [data.fold_indices(a, b) for a, b in FOLDS]
    constant = np.load(WORK_DIR / "density_constant.npz")["q"].astype(float)
    parts, position = [], 0
    for _, test in folds:
        parts.append(pinball_table(data, test, constant[position: position + len(test)]).mean())
        position += len(test)

    def objective(trial):
        arch = trial.suggest_categorical("arch", ["lstm", "gru", "attention_lstm"])
        params = {"hidden": trial.suggest_categorical("hidden", [16, 32, 48, 64]),
                  "layers": trial.suggest_int("layers", 1, 2), "dropout": trial.suggest_float("dropout", 0.1, 0.5)}
        lr = trial.suggest_float("lr", 5e-4, 6e-3, log=True)
        seq_len = trial.suggest_categorical("seq_len", [20, 40, 60])
        scores = []
        for step, (train, test) in enumerate(folds):
            q = fit_quantile_net(arch, data, train, test, lr=lr, seq_len=seq_len, params=params, epochs=20, patience=4)
            scores.append(pinball_table(data, test, q).mean() / parts[step])
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("folds", [round(float(s), 4) for s in scores])
        return float(np.mean(scores))

    study = optuna.create_study(study_name=STUDY, storage=storage(), load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=args.worker, constant_liar=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    study.optimize(objective, timeout=args.seconds)
    if args.worker == 0:
        best = study.best_trial
        print(f"{len(study.trials)} trials, best {best.value:.4f} folds {best.user_attrs.get('folds')} {best.params}")


if __name__ == "__main__":
    main()
