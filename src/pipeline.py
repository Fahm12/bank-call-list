"""Who to call next, on a real bank campaign.

The UCI Bank Marketing data is 41,188 real phone contacts from a Portuguese bank
between May 2008 and November 2010, each labelled with whether the client
subscribed to a term deposit. The question a call centre actually has is not
"what is the probability for this client" but "I have N calls today, which N
clients, and what does that buy me over calling anyone".

Two traps sit in this dataset and both are handled out loud:

1. `duration` is the length of the call. It is known only after the call and it
   nearly determines the outcome, so a model that keeps it looks excellent and
   is useless. It is dropped from every headline number and kept only for the
   side-by-side that shows what it is worth.
2. There is no date column, only a month name, but the file is ordered by
   contact date. So the holdout is the last fifth of the rows in file order,
   never a random split. The last fifth turns out to be a different regime: the
   share of clients the bank had spoken to before goes from 7% to 41%, and the
   three-month interest rate falls from 5.0 to 0.6. That is the point of the
   exercise, not a nuisance.

    python -m src.pipeline
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "bank-additional" / "bank-additional-full.csv"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

TARGET = "y"
LEAKY = "duration"
COLD = "poutcome"  # "nonexistent" means the bank had never contacted this client


def load() -> pd.DataFrame:
    frame = pd.read_csv(DATA, sep=";")
    frame[TARGET] = (frame[TARGET] == "yes").astype(int)
    return frame


def split(frame: pd.DataFrame, share: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = int(len(frame) * share)
    return frame.iloc[:cut].copy(), frame.iloc[cut:].copy()


def random_split(frame: pd.DataFrame, share: float = 0.8, seed: int = 0):
    order = np.random.default_rng(seed).permutation(len(frame))
    cut = int(len(frame) * share)
    return frame.iloc[order[:cut]].copy(), frame.iloc[order[cut:]].copy()


def prep_for(train: pd.DataFrame, features: list[str]) -> ColumnTransformer:
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(train[c])]
    categorical = [c for c in features if c not in numeric]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def fit(train: pd.DataFrame, features: list[str], kind: str) -> Pipeline:
    if kind == "logistic":
        clf = LogisticRegression(max_iter=3000, C=0.5)
    else:
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                             max_leaf_nodes=15, min_samples_leaf=40,
                                             random_state=0)
    return Pipeline([("prep", prep_for(train, features)), ("clf", clf)]).fit(
        train[features], train[TARGET])


def rule_scores(train: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    """The heuristic a person would use: the ones who said yes last time, first.

    Scored with the conversion rate that group actually had in training, so it is
    a probability and can be compared with the models on the same terms.
    """
    rate = train.groupby(COLD)[TARGET].mean()
    return frame[COLD].map(rate).fillna(float(train[TARGET].mean())).to_numpy()


def curve(y: np.ndarray, score: np.ndarray, steps: int = 100) -> list[dict]:
    """Conversions per 1,000 calls as the list grows, plus the share of all conversions reached."""
    order = np.argsort(-score, kind="stable")
    sorted_y = y[order]
    total = len(sorted_y)
    total_conversions = int(sorted_y.sum())
    rows = []
    for step in range(1, steps + 1):
        k = max(1, int(total * step / steps))
        conversions = int(sorted_y[:k].sum())
        rows.append({
            "share_called": round(step / steps, 4),
            "calls": k,
            "per_1000": round(conversions / k * 1000, 1),
            "captured": round(conversions / max(1, total_conversions), 4),
        })
    return rows


def calls_to_capture(y: np.ndarray, score: np.ndarray, share: float) -> float:
    order = np.argsort(-score, kind="stable")
    cumulative = np.cumsum(y[order])
    index = int(np.searchsorted(cumulative, share * y.sum())) + 1
    return round(index / len(y), 4)


def evaluate(name: str, y: np.ndarray, score: np.ndarray) -> dict:
    return {
        "strategy": name,
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "brier": round(float(brier_score_loss(y, score)), 4),
        "conversions_per_1000_at_10pct": next(
            row["per_1000"] for row in curve(y, score) if row["share_called"] >= 0.1),
        "calls_to_capture_50pct": calls_to_capture(y, score, 0.5),
        "calls_to_capture_80pct": calls_to_capture(y, score, 0.8),
        "curve": curve(y, score),
    }


def assess(train: pd.DataFrame, test: pd.DataFrame, features: list[str],
           label: str) -> dict:
    y = test[TARGET].to_numpy()
    rng = np.random.default_rng(0)
    out = {"label": label, "rows": int(len(test)),
           "conversion_rate": round(float(y.mean()), 4),
           "strategies": {
               "random": evaluate("call anyone", y, rng.random(len(test))),
               "rule_previous_success": evaluate("the ones who said yes last time",
                                                 y, rule_scores(train, test)),
           }}
    for kind in ("logistic", "boosting"):
        pipe = fit(train, features, kind)
        out["strategies"][kind] = evaluate(kind, y, pipe.predict_proba(test[features])[:, 1])
    return out


def main() -> None:
    frame = load()
    honest = [c for c in frame.columns if c not in (TARGET, LEAKY)]
    with_leak = honest + [LEAKY]

    time_train, time_test = split(frame)
    rand_train, rand_test = random_split(frame)
    cold_train, cold_test = time_train, time_test[time_test[COLD] == "nonexistent"].copy()

    views = {
        "cold_list": assess(cold_train, cold_test, honest,
                            "the last fifth, limited to clients never contacted before"),
        "time_split": assess(time_train, time_test, honest,
                             "the last fifth of the contacts, in date order"),
        "random_split": assess(rand_train, rand_test, honest,
                               "a random fifth (the flattering number)"),
    }

    # what the leak is worth, on the same two splits
    leaks = {}
    for name, (train, test) in (("time_split", (time_train, time_test)),
                                ("random_split", (rand_train, rand_test))):
        y = test[TARGET].to_numpy()
        clean = fit(train, honest, "boosting").predict_proba(test[honest])[:, 1]
        dirty = fit(train, with_leak, "boosting").predict_proba(test[with_leak])[:, 1]
        leaks[name] = {
            "auc_without_duration": round(float(roc_auc_score(y, clean)), 4),
            "auc_with_duration": round(float(roc_auc_score(y, dirty)), 4),
            "calls_to_capture_50pct_without": calls_to_capture(y, clean, 0.5),
            "calls_to_capture_50pct_with": calls_to_capture(y, dirty, 0.5),
        }

    summary = {
        "data": {
            "source": "UCI Machine Learning Repository, Bank Marketing (bank-additional-full)",
            "url": "https://archive.ics.uci.edu/dataset/222/bank+marketing",
            "rows": int(len(frame)),
            "train_rows": int(len(time_train)),
            "holdout_rows": int(len(time_test)),
            "conversion_rate_all": round(float(frame[TARGET].mean()), 4),
            "conversion_rate_train": round(float(time_train[TARGET].mean()), 4),
            "conversion_rate_holdout": round(float(time_test[TARGET].mean()), 4),
            "split": "last 20% of rows in file order; the file is ordered by contact date",
            "regime_shift": {
                "share_contacted_before_train": round(float((time_train[COLD] != "nonexistent").mean()), 3),
                "share_contacted_before_holdout": round(float((time_test[COLD] != "nonexistent").mean()), 3),
                "euribor3m_train": [round(float(time_train["euribor3m"].min()), 2),
                                    round(float(time_train["euribor3m"].max()), 2)],
                "euribor3m_holdout": [round(float(time_test["euribor3m"].min()), 2),
                                      round(float(time_test["euribor3m"].max()), 2)],
            },
        },
        "duration_leak": leaks,
        "views": views,
    }
    REPORTS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (DOCS / "data.json").write_text(json.dumps({
        "meta": summary["data"],
        "views": {name: {"label": view["label"], "rows": view["rows"],
                         "conversion_rate": view["conversion_rate"],
                         "curves": {k: v["curve"] for k, v in view["strategies"].items()},
                         "summary": {k: {kk: vv for kk, vv in v.items() if kk != "curve"}
                                     for k, v in view["strategies"].items()}}
                  for name, view in views.items()},
    }, indent=1), encoding="utf-8")

    for name, view in views.items():
        print(f"\n== {name}: {view['label']}  rows={view['rows']}  "
              f"conversion={view['conversion_rate']}")
        for key, res in view["strategies"].items():
            print(f"   {key:22s} auc={res['roc_auc']:.3f}  "
                  f"half the conversions in {res['calls_to_capture_50pct']*100:.0f}% of calls  "
                  f"80% in {res['calls_to_capture_80pct']*100:.0f}%")
    print("\n== the duration column")
    print(json.dumps(leaks, indent=2))


if __name__ == "__main__":
    main()
