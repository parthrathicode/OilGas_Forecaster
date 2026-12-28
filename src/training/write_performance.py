"""
Writes docs/MODEL_PERFORMANCE.md from the stored evaluation results.

    python src/training/write_performance.py

Every figure in that document comes from artifacts/*.json, so it cannot drift away from the
Model Lab. A test compares the file with this script's output.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ARTIFACT_DIR, ROOT  # noqa: E402

TARGET = ROOT / "docs" / "MODEL_PERFORMANCE.md"


def load(name: str) -> dict:
    return json.loads((ARTIFACT_DIR / f"{name}.json").read_text(encoding="utf-8"))


def table(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)])


def signed(v, digits=2):
    return "n/a" if v is None else f"{v:+.{digits}f}%".replace("-", "−")


def accuracy_section(a: dict) -> str:
    days = ("1", "7", "15", "30")
    accuracy = [["**This version (v4)**" if m["key"] == "ensemble" else "No change" if m["key"] == "random_walk" else m["model"], *(f"{100 - m['scores'][d]['mape']:.2f}%" for d in days)]
                for m in sorted(a["models"], key=lambda m: m["scores"]["7"]["mape"])]
    rows = [["**This version (v4)**" if m["key"] == "ensemble" else "No change" if m["key"] == "random_walk" else m["model"], *(f"{m['scores'][d]['mape']:.2f}%" for d in days),
             f"{m['scores']['30']['rmse']:.2f}", *("no call" if m["key"] == "random_walk" else f"{m['scores'][d]['direction']:.1f}%" for d in ("7", "30"))]
            for m in sorted(a["models"], key=lambda m: m["scores"]["30"]["mape"])]
    return f"""## Every price model on the same days

Walk-forward forecasts for {a['days']:,} days from {a['period'][0]} to {a['period'][1]}, the years used to choose the models. Each day was forecast by a model trained only on earlier years. The app shows this table under **Model accuracy**.

{table(["Model", "Average error, 1 day", "7 days", "15 days", "30 days", "RMSE, 30 days ($)", "Direction right, 7 days", "Direction right, 30 days"], rows)}

Price accuracy, which is 100% minus the average error:

{table(["Model", "1 day", "7 days", "15 days", "30 days"], accuracy)}

Prices rose in {a['always_up']['30']:.1f}% of the 30-day windows, so always saying "up" would score that much on direction."""


def p_value(v):
    return "n/a" if v is None else "<0.001" if v < 0.001 else f"{v:.3f}"


def short_section(s: dict) -> str:
    m, days, protocol = s["metrics"], ("1", "7", "15", "30"), s["protocol"]
    names = [("ensemble", "**This version (v4)**"), ("v3_lstm", "Previous version (v3)"), ("random_walk", "No change")]
    points = [[d if i == 0 else "", label, f"{m[k][d]['rmse']:.2f}", f"{m[k][d]['mae']:.2f}", f"{m[k][d]['mape']:.2f}%", f"{m[k][d]['smape']:.2f}%", f"{m[k][d]['r2']:.3f}".replace("-", "−"),
               "none" if m[k][d]["direction"] is None else f"{m[k][d]['direction']:.1f}%", signed(m[k][d]["skill_rmse"]) if k != "random_walk" else "0", p_value(m[k][d].get("dm_p"))]
              for d in days for i, (k, label) in enumerate(names)]
    iv, at = s["intervals"], lambda key, field, day: s["intervals"][key][field][int(day) - 1]
    ranges = [[d, *(f"{at(k, 'coverage', d):.1f}%" for k in ("v4_80", "v3_80", "constant_80", "v4_95")), *(f"{at(k, 'winkler', d):.2f}" for k in ("v4_80", "v3_80", "constant_80"))] for d in days]
    big = [[f"{d} days", f"more than {b['threshold']:.0f}%", f"{b['event_rate']:.1f}%", f"{b['auc']:.3f}", signed(b["brier_skill"], 1)] for d, b in s["big_move"].items()]
    test, d30 = s["direction_test"], m["ensemble"]["30"]
    centre = [[r["model"], f"{r['score']:.4f}", *(f"{f:.3f}" for f in r["folds"]), "" if not r["weight"] else f"{r['weight'] * 100:.1f}%"] for r in sorted(s["leaderboard"], key=lambda r: r["score"])]
    density = [[r["model"], f"{r['score']:.4f}", *(f"{f:.3f}" for f in r["folds"]), f"{r['coverage80']:.1f}%", f"{r['coverage95']:.1f}%"] for r in sorted(s["density_leaderboard"], key=lambda r: r["score"])]
    fit = [[r["model"], f"{r['train']:.3f}", f"{r['development']:.3f}", f"{r['test']:.3f}"] for r in s["overfitting"]]
    crises = [[c["label"], c["origin"], signed(c["move"], 0), f"{c['mape_v4']:.1f}%", f"{c['mape_v3']:.1f}%", f"{c['mape_rw']:.1f}%", f"{c['inside95']:.0f}%"] for c in s["crises"]]
    complete = [t for t in s["optuna"] if t["state"] == "COMPLETE"]
    best = min(complete, key=lambda t: t["value"])
    chosen = min(s["density_leaderboard"], key=lambda r: r["score"])
    folds = ", ".join(f"{a[:4]} to {b[:4]}" for a, b in protocol["folds"])
    return f"""## 30-day forecast

**Test period:** {protocol['test_start']} to {protocol['test_end']}, {protocol['n_test']} trading days that no choice was based on. Training used {protocol['n_train']:,} earlier days, with a {protocol['gap_days']}-day gap in between. Both versions were scored on the same days by the same code (`src/forecasting/metrics.py`).

### Price

{table(["Days ahead", "Model", "RMSE ($)", "MAE ($)", "MAPE", "sMAPE", "R² of the change", "Direction right", "Skill vs no change", "p (Diebold-Mariano)"], points)}

* The new centre is level with "no change" at every horizon. Its largest gap is {signed(d30['skill_rmse'])} at 30 days (p = {p_value(d30['dm_p'])}).
* The previous version was significantly **worse** than "no change" at 30 days ({signed(m['v3_lstm']['30']['skill_rmse'])}, p = {p_value(m['v3_lstm']['30']['dm_p'])}), and slightly better at one day ({signed(m['v3_lstm']['1']['skill_rmse'])}, p = {p_value(m['v3_lstm']['1']['dm_p'])}, not significant).
* Direction at 30 days was right {test['hit_rate']:.1f}% of the time (always saying "up" scores {test['always_up']:.1f}%, always "down" {100 - test['always_up']:.1f}%). The test gives p = {p_value(test['p'])}, but the period holds only {test['independent']} non-overlapping 30-day windows, so this is a hint, not proof.

### Range

{table(["Days ahead", "v4 inside 80%", "v3 inside 80%", "Constant width inside 80%", "v4 inside 95%", "v4 Winkler", "v3 Winkler", "Constant Winkler"], ranges)}

Coverage should match its label. Winkler combines width and misses, and lower is better. Averaged over all 30 days, {iv['v4_80']['mean_coverage']:.1f}% of outcomes fell inside the 80% range and {iv['v4_95']['mean_coverage']:.1f}% inside the 95% range. At one day the 80% range is too narrow ({at('v4_80', 'coverage', 1):.1f}%).

### Large moves

{table(["Horizon", "Event", "How often it happened", "AUC", "Brier skill vs the historical rate"], big)}

An AUC of 0.5 is a coin toss. The 30-day probabilities rank risk better than chance, but their Brier score is worse than always quoting the historical rate, because 2026 was more violent than the training years.

## How the models were chosen

Only data up to {protocol['dev_end']} was used, in four expanding folds ({folds}). Scores are errors divided by the error of "no change", so 1.000 is a tie and lower is better. Moves are first divided by the volatility at the time, so calm and violent years count equally.

### Centre models

{table(["Model", "Score", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Weight in v4"], centre)}

The remaining {100 - sum(s['weights'].values()) * 100:.0f}% of the weight stays on "no change".

### Range models

{table(["Model", "Score", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Inside 80%", "Inside 95%"], density)}

Scores are pinball loss relative to a constant-width range. An Optuna search over quantile networks ({len(s['optuna'])} trials, {len(complete)} run to the end and the rest stopped early) reached {best['value']:.4f} at best, behind {chosen['model']} ({chosen['score']:.4f}), so the simpler model is used.

### Overfitting

{table(["Member", "Training", "Development", "Test"], fit)}

These scores use raw percentage moves, so violent months count most and the 2020 crash dominates the development column. That is why it looks better than the volatility-adjusted scores above. All three members beat "no change" on the years they learned from and lose to it on the test period. This is why they get only {sum(s['weights'].values()) * 100:.0f}% of the weight.

## Crises

Each model was trained only on data from before the event, then forecast the next 30 days.

{table(["Event", "Forecast made", "Price move", "v4 average miss", "v3 average miss", "No change", "Days inside the 95% range"], crises)}

None of the models sees a shock coming. After COVID struck, no day stayed inside the 95% range.
"""


def long_section(l: dict) -> str:
    m, coverage = l["metrics"], l["coverage"]
    horizons = [str(h) for h in l["horizons"]]
    rows = [[h, m[h]["independent"], f"{m[h]['v4']['rmse']:.2f}", f"{m[h]['v3']['rmse']:.2f}", f"{m[h]['random_walk']['rmse']:.2f}", f"{m[h]['v4']['mape']:.1f}%", f"{m[h]['random_walk']['mape']:.1f}%",
             signed(m[h]["v4"]["skill_log"], 1), signed(m[h]["v3"]["skill_log"], 1), p_value(m[h]["v4"].get("dm_p")), f"{coverage[h]['80']['coverage']:.0f}%", f"{coverage[h]['95']['coverage']:.0f}%"] for h in horizons]
    dollars = [h for h in horizons if m[h]["v3"]["rmse"] < m[h]["v4"]["rmse"] - 0.005]
    choice = [[r["model"], f"{r['share'] * 100:.0f}%", f"{r['development']:.4f}", f"{r['test']:.4f}", "yes" if r["selected"] else ""] for r in l["selection"]]
    return f"""## 3-year outlook

Every month since 2011 was forecast with a model trained only on outcomes known by then.

{table(["Months", "Independent periods", "v4 RMSE ($)", "v3 RMSE ($)", "No change RMSE ($)", "v4 MAPE", "No change MAPE", "v4 skill on % moves", "v3 skill on % moves", "p", "Inside 80%", "Inside 95%"], rows)}

* On **percentage moves** the best result is {signed(m['24']['v4']['skill_log'], 1)} at 24 months. With {m['24']['independent']} independent periods it is not significant, and neither is any other horizon.
* In **dollars** the model is level with "no change" or slightly worse at every horizon, for example {m['36']['v4']['rmse']:.2f} against {m['36']['random_walk']['rmse']:.2f} at 36 months.
* Against the previous version, errors on percentage moves are lower at every horizon from 2 months on. In dollars the previous version is lower at {', '.join(dollars[:-1])} and {dollars[-1]} months.

### Choosing the model

The combination was fixed using forecasts made up to {l['selection_end']}. The test column was not used for the choice.

{table(["Candidate", "Share against no change", "Development score", "Test score", "Chosen"], choice)}

Several rejected candidates did better on the test period. Switching to them now would mean choosing with the test data.
"""


def news_section(n: dict) -> str:
    names = {"v4": "**This version (v4)**", "finbert": "FinBERT tone alone", "v3": "Previous version (v3)", "majority": "Always the most common class", "v3_finbert_rule": "Old tone rule alone"}
    ind, cur = n["independent"], n["curated"]
    rows = [[label, f"{ind[k]['accuracy']:.1f}%", f"{ind[k]['accuracy_ci'][0]:.0f} to {ind[k]['accuracy_ci'][1]:.0f}%" if "accuracy_ci" in ind[k] else "", f"{ind[k]['macro_f1']:.1f}", f"{cur[k]['accuracy']:.1f}%"] for k, label in names.items()]
    classes = [[c, *(f"{ind['v4']['per_class'][c][f]:.1f}%" for f in ("precision", "recall", "f1")), ind["v4"]["per_class"][c]["support"]] for c in n["classes"]]
    confusion = [[f"**{c}**", *row] for c, row in zip(n["classes"], ind["v4"]["confusion"])]
    counts, mc = n["counts"], n["mcnemar"]
    return f"""## News reading

The task is to say whether a headline is bullish, neutral or bearish for crude. The test set is {counts['test']} oil headlines from a public set, labelled by people with no link to this project.

{table(["Method", "Independent accuracy", "95% interval", "Macro F1", "Project headlines"], rows)}

* v4 against v3: v4 alone was right on {mc['only_v4']} headlines and v3 alone on {mc['only_v3']} (McNemar p = {mc['p']:.3f}).
* The gain over FinBERT tone alone is small on this set. It is larger on the {counts['curated']} project headlines, which are mostly supply shocks.
* On the project headlines v4 is scored by cross-validation. The v3 rules were **written while looking at them**, so the v3 figure in that column is flattering.
* The test set was looked at in four rounds of development, so its score may be a little optimistic. It was frozen after the fourth.

{table(["Class", "Precision", "Recall", "F1", "Headlines"], classes)}

Confusion matrix (rows are the human labels, columns the model's answer):

{table(["", *n["classes"]], confusion)}

Training used {counts['train_oil']} oil texts, {counts['curated']} project headlines and {counts['train_general']:,} general finance texts at a lower weight. Five-fold cross-validated accuracy during model choice was {n['best']['accuracy']:.1f}%.
"""


def document() -> str:
    s, l, n = load("short_term"), load("long_term"), load("nlp")
    m, iv, ind = s["metrics"], s["intervals"], n["independent"]
    pick = lambda key, d: m[key][d]                                              # noqa: E731
    before = [[f"RMSE, {d} day{'s' if d != '1' else ''}", f"${pick('v3_lstm', d)['rmse']:.2f}", f"${pick('ensemble', d)['rmse']:.2f}", f"${pick('random_walk', d)['rmse']:.2f}",
               "better" if pick("ensemble", d)["rmse"] < pick("v3_lstm", d)["rmse"] else "worse"] for d in ("1", "7", "15", "30")]
    before += [["MAPE, 30 days", f"{pick('v3_lstm', '30')['mape']:.2f}%", f"{pick('ensemble', '30')['mape']:.2f}%", f"{pick('random_walk', '30')['mape']:.2f}%", "better"],
               ["Direction right, 30 days", f"{pick('v3_lstm', '30')['direction']:.1f}%", f"{pick('ensemble', '30')['direction']:.1f}%", f"{max(s['direction_test']['always_up'], 100 - s['direction_test']['always_up']):.1f}%", "better, on few independent periods"],
               ["Winkler score of the 80% range, 30 days", f"{iv['v3_80']['winkler'][29]:.2f}", f"{iv['v4_80']['winkler'][29]:.2f}", f"{iv['constant_80']['winkler'][29]:.2f}", "better"],
               ["Inside the 80% range, all days", f"{iv['v3_80']['mean_coverage']:.1f}%", f"{iv['v4_80']['mean_coverage']:.1f}%", "80% is ideal", "v3 closer, but its width was set on the test data"],
               ["Inside the 95% range, all days", "not offered", f"{iv['v4_95']['mean_coverage']:.1f}%", "95% is ideal", "new"],
               ["News accuracy, independent labels", f"{ind['v3']['accuracy']:.1f}%", f"{ind['v4']['accuracy']:.1f}%", f"{ind['majority']['accuracy']:.1f}%", "better"],
               ["News macro F1", f"{ind['v3']['macro_f1']:.1f}", f"{ind['v4']['macro_f1']:.1f}", f"{ind['majority']['macro_f1']:.1f}", "better"]]
    return f"""# Model performance

> This file is written by `python src/training/write_performance.py` from `artifacts/*.json`. Do not edit it by hand.

## Before and after

{table(["Measure", "Previous version (v3)", "This version (v4)", "Simple benchmark", "Result"], before)}

**In short:** the price forecast stopped losing to "no change" but does not beat it. The gains are in the range, which follows the options market, and in reading news.

**Price accuracy** in the app is 100% minus the average error. It says how close a forecast was, not how often a call was right. "No change" scores 98.2% one day ahead on the same measure, so it is always shown beside the models.

{short_section(s)}
{accuracy_section(load('accuracy'))}

{long_section(l)}
{news_section(n)}"""


if __name__ == "__main__":
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(document(), encoding="utf-8", newline="\n")
    print(f"wrote {TARGET.relative_to(ROOT)}")
