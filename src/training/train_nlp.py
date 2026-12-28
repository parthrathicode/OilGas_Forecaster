"""
Trains and evaluates the oil-impact head on top of FinBERT.

Labels come from the public "Twitter Financial News Sentiment" set (MIT licence), annotated by
people unconnected to this project. The oil items in its *validation* split are the test set and are
only used for the final score; model choice uses cross-validation on the training split.

The 60 headlines written for this project (``nlp_benchmark``) cover supply shocks that are rare in
tweets. They are training data here, so their score is reported from cross-validation only.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score,  # noqa: E402
                             roc_curve)
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from config import ARTIFACT_DIR, ROOT  # noqa: E402
from forecasting.protocol import WORK_DIR  # noqa: E402
from nlp_benchmark import BENCHMARK  # noqa: E402
from nlp_scorer import CLASSES, FinBert, domain_features, impact_inputs, impact_logits, signals  # noqa: E402
from report_short import clean  # noqa: E402

SETTINGS = [(c, w) for c in (0.003, 0.01, 0.03) for w in (0.0, 0.3)]
PRIORS = (0.0, 0.5, 1.0, 1.5, 2.0)


def embeddings(texts):
    cache = WORK_DIR / "finbert_embeddings.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["texts"]) == list(texts):
            return z["embedding"], z["tone"]
    embedding, tone = FinBert().encode(list(texts), batch=32)
    np.savez_compressed(cache, texts=np.array(texts, dtype=object), embedding=embedding, tone=tone)
    return embedding, tone


def fit_head(X, y, weights, C):
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    model = LogisticRegression(C=C, max_iter=500, class_weight="balanced").fit((X - mean) / std, y, sample_weight=weights)
    order = [list(model.classes_).index(c) for c in CLASSES]
    # Fold the standardisation into the coefficients, so inference is one matrix product.
    coef = model.coef_[order] / std
    return {"coef": coef, "intercept": model.intercept_[order] - coef @ mean}


def head_probabilities(head, X):
    logits = impact_logits(head, X, X[:, -5:])         # the last five inputs are the domain signals
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def summary(truth, predicted, probability=None):
    precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, labels=CLASSES, zero_division=0)
    n, accuracy = len(truth), accuracy_score(truth, predicted)
    half = 1.96 * np.sqrt(accuracy * (1 - accuracy) / n)
    out = {"n": n, "accuracy": accuracy * 100, "accuracy_ci": [(accuracy - half) * 100, min(accuracy + half, 1) * 100],
           "macro_f1": f1_score(truth, predicted, labels=CLASSES, average="macro") * 100,
           "confusion": confusion_matrix(truth, predicted, labels=CLASSES),
           "per_class": {c: {"precision": precision[i] * 100, "recall": recall[i] * 100, "f1": f1[i] * 100, "support": int(support[i])}
                         for i, c in enumerate(CLASSES)}}
    if probability is not None:
        out["roc"] = {}
        for i, c in enumerate(CLASSES):
            fpr, tpr, _ = roc_curve(np.asarray(truth) == c, probability[:, i])
            out["roc"][c] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc_score(np.asarray(truth) == c, probability[:, i])}
        confidence = probability.max(axis=1)
        right = np.asarray(truth) == np.asarray(predicted)
        edges = np.linspace(1 / 3, 1, 9)
        out["confidence"] = {"edges": edges * 100, "correct": np.histogram(confidence[right], edges)[0],
                             "wrong": np.histogram(confidence[~right], edges)[0]}
    return out


def main():
    started = time.time()
    table = pd.read_csv(ROOT / "data" / "labelled" / "finance_tweets_oil.csv")
    curated = pd.DataFrame(BENCHMARK, columns=["text", "label", "risk"])
    texts = table["text"].tolist() + curated["text"].tolist()
    embedding, tone = embeddings(texts)
    domain = np.stack([domain_features(signals(t)) for t in texts])
    X = impact_inputs(embedding, tone, domain)
    n = len(table)
    y, oil, train = table["label"].to_numpy(), table["oil"].to_numpy(), (table["split"] == "train").to_numpy()
    fit_rows, extra, test = np.flatnonzero(train & oil), np.flatnonzero(train & ~oil), np.flatnonzero(~train & oil)

    y = np.concatenate([y, curated["label"].to_numpy()])
    own_rows = np.arange(n, len(texts))
    pool = np.concatenate([fit_rows, own_rows])

    def fit(rows, C, w):
        everything = np.concatenate([rows, extra]) if w else rows
        weights = np.concatenate([np.ones(len(rows)), np.full(len(extra), w)]) if w else np.ones(len(rows))
        return fit_head(X[everything], y[everything], weights, C)

    search, best = [], None
    source = np.array([f"{label}{i >= n}" for i, label in zip(pool, y[pool])])      # keep both sources in every fold
    splits = list(StratifiedKFold(5, shuffle=True, random_state=0).split(pool, source))
    for C, w in SETTINGS:
        fold_heads = [fit(pool[a], C, w) for a, _ in splits]
        for prior in PRIORS:
            out = np.empty(len(pool), dtype=object)
            for fold_head, (_, b) in zip(fold_heads, splits):
                out[b] = np.array(CLASSES)[head_probabilities({**fold_head, "prior": prior}, X[pool[b]]).argmax(axis=1)]
            row = {"C": C, "general_weight": w, "prior": prior, "accuracy": accuracy_score(y[pool], out) * 100,
                   "macro_f1": f1_score(y[pool], out, average="macro") * 100}
            search.append(row)
            if best is None or row["macro_f1"] > best["macro_f1"]:
                best, held_out = row, out
    head = {**fit(pool, best["C"], best["general_weight"]), "prior": best["prior"]}
    np.savez(ARTIFACT_DIR / "models" / "impact_head.npz", **head)

    probability = head_probabilities(head, X)
    systems = {
        "v4": np.array(CLASSES)[probability.argmax(axis=1)],
        "v3": np.array(["Bearish", "Neutral", "Bullish"])[(domain[:, 4] + 1).astype(int)],
        "finbert": np.array(["Bullish", "Bearish", "Neutral"])[tone.argmax(axis=1)],
        "v3_finbert_rule": np.array(["Bearish", "Bullish", "Neutral"])[tone.argmax(axis=1)],
        "majority": np.full(len(texts), "Neutral", dtype=object),
    }
    independent = {name: summary(y[test], p[test], probability[test] if name == "v4" else None) for name, p in systems.items()}
    own = {name: summary(curated["label"].to_numpy(), held_out[len(fit_rows):] if name == "v4" else p[n:]) for name, p in systems.items()}

    # Paired comparison with v3 on the independent test set (exact McNemar test).
    from scipy.stats import binomtest
    a, b = systems["v4"][test] == y[test], systems["v3"][test] == y[test]
    only_v4, only_v3 = int((a & ~b).sum()), int((~a & b).sum())
    examples = [{"text": texts[i], "label": y[i], "v4": systems["v4"][i], "confidence": probability[i].max() * 100,
                 "correct": bool(systems["v4"][i] == y[i])} for i in test]
    report = {"classes": CLASSES, "search": search, "best": best, "independent": independent, "curated": own,
              "mcnemar": {"only_v4": only_v4, "only_v3": only_v3, "p": binomtest(only_v4, only_v4 + only_v3, 0.5).pvalue},
              "examples": sorted(examples, key=lambda e: -e["confidence"]),
              "counts": {"train_oil": len(fit_rows), "train_general": len(extra), "test": len(test), "curated": len(curated)},
              "train_distribution": {c: int((y[fit_rows] == c).sum()) for c in CLASSES}}
    (ARTIFACT_DIR / "nlp.json").write_text(json.dumps(clean(report)), encoding="utf-8")
    print("best", clean(best, 3))
    for title, block in (("independent", independent), ("curated (written by the project)", own)):
        print(title, {k: (round(v["accuracy"], 1), round(v["macro_f1"], 1)) for k, v in block.items()})
    print("McNemar", clean(report["mcnemar"]), f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
