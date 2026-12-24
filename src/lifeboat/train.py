"""Compare the models, choose one by a fixed rule, then test it once on held-out passengers."""

import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold

from lifeboat import data
from lifeboat.explain import explain
from lifeboat.models import best_device, candidates

REPORTS = Path("reports")
MODEL_PATH = Path("models/lifeboat.joblib")
REPEATS = 3
FOLDS = 5


def score(y, p) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def tuned(estimator, grid: dict, seed: int):
    """Wrap an estimator in an inner 3-fold search, or return it unchanged if nothing to tune."""
    if not grid:
        return clone(estimator)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    return GridSearchCV(clone(estimator), grid, scoring="roc_auc", cv=inner)


def fit_and_score(estimator, grid, X, y, train_idx, valid_idx, seed: int) -> dict[str, float]:
    model = tuned(estimator, grid, seed)
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    return score(y.iloc[valid_idx], model.predict_proba(X.iloc[valid_idx])[:, 1])


def cross_validate(estimator, grid, X, y, groups=None, on_gpu: bool = False) -> list[dict]:
    """Repeated nested cross-validation: tuning never sees the fold being scored.

    With `groups`, everyone on the same ticket stays in the same fold.
    """
    splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
    tasks = [
        joblib.delayed(fit_and_score)(estimator, grid, X, y, train_idx, valid_idx, repeat)
        for repeat in range(REPEATS)
        for train_idx, valid_idx in splitter(FOLDS, shuffle=True, random_state=repeat).split(
            X, y, groups
        )
    ]
    # Small GPU jobs leave the card half idle, so a few share it. CPU models use every core.
    workers = {"n_jobs": 4, "backend": "threading"} if on_gpu else {"n_jobs": -1}
    return joblib.Parallel(**workers)(tasks)


def summarise(folds: list[dict]) -> dict[str, dict[str, float]]:
    table = pd.DataFrame(folds)
    return {m: {"mean": float(table[m].mean()), "std": float(table[m].std())} for m in table}


def choose(summary: dict[str, dict]) -> str:
    """Pick the simplest model whose ROC-AUC is within one standard error of the best.

    `summary` is ordered from simplest to most complex. Repeats reuse the same rows, so the
    standard error uses the number of folds and not the number of fits.
    """
    best = max(summary.values(), key=lambda s: s["roc_auc"]["mean"])["roc_auc"]
    cutoff = best["mean"] - best["std"] / np.sqrt(FOLDS)
    return next(name for name, s in summary.items() if s["roc_auc"]["mean"] >= cutoff)


def bootstrap_interval(y, p, metric: str, rounds: int = 2000) -> list[float]:
    rng = np.random.default_rng(data.SEED)
    y, p = np.asarray(y), np.asarray(p)
    values = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            values.append(score(y[idx], p[idx])[metric])
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def slice_table(test: pd.DataFrame, p: np.ndarray) -> list[dict]:
    frame = test.assign(p=p, correct=(p >= 0.5) == test["survived"])
    rows = []
    for (sex, pclass), g in frame.groupby(["sex", "pclass"]):
        rows.append(
            {
                "sex": sex, "class": int(pclass), "passengers": len(g),
                "actual_rate": float(g["survived"].mean()),
                "predicted_rate": float(g["p"].mean()),
                "accuracy": float(g["correct"].mean()),
            }
        )  # fmt: skip
    return rows


def plot_data(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    by_class = df.pivot_table(index="pclass", columns="sex", values="survived")
    by_class.index = by_class.index.astype(int)
    by_class.plot.bar(ax=axes[0], rot=0, color=["#c8553d", "#2f6690"])
    axes[0].set(title="Sex and class", xlabel="Class", ylabel="Survival rate")
    bands = pd.cut(df["age"], [0, 13, 18, 30, 45, 60, 81], right=False,
                   labels=["0-12", "13-17", "18-29", "30-44", "45-59", "60+"])  # fmt: skip
    df.groupby(bands, observed=True)["survived"].mean().plot.bar(ax=axes[1], rot=0, color="#588157")
    axes[1].set(title="Age", xlabel="Age band")
    known = df["cabin"].notna().map({True: "Known", False: "Missing"})
    table = df.assign(cabin=known).pivot_table(index="pclass", columns="cabin", values="survived")
    table.index = table.index.astype(int)
    table.plot.bar(ax=axes[2], rot=0, color=["#588157", "#b0b0b0"])
    axes[2].set(title="Cabin recorded or not", xlabel="Class")
    fig.tight_layout()
    fig.savefig(REPORTS / "survival_patterns.png", dpi=130)
    plt.close(fig)


def plot_importance(contributions: pd.DataFrame, unit: str) -> pd.Series:
    importance = contributions.abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    importance.plot.barh(ax=ax, color="#2f6690")
    ax.set(xlabel=f"Average size of effect ({unit})", title="What drives the predictions")
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_importance.png", dpi=130)
    plt.close(fig)
    return importance[::-1]


def fit_seconds(estimator, X, y, device: str) -> float:
    model = clone(estimator).set_params(model__device=device)
    model.fit(X, y)  # warm-up, so one-off GPU start-up is not counted
    start = time.perf_counter()
    for _ in range(3):
        model.fit(X, y)
    return (time.perf_counter() - start) / 3


def run(device: str | None = None) -> dict:
    warnings.filterwarnings("ignore", message=".*mismatched devices.*")
    device = device or best_device()
    print(f"XGBoost device: {device}")
    REPORTS.mkdir(exist_ok=True)

    df = data.load()
    train, test = data.split(df)
    X, y, groups = train[data.INPUT_COLUMNS], train["survived"], train["ticket"]
    plot_data(train)

    models = candidates(device)
    summary, grouped_summary = {}, {}
    for name, (estimator, grid) in models.items():
        on_gpu = name == "xgboost" and device == "cuda"
        summary[name] = summarise(cross_validate(estimator, grid, X, y, None, on_gpu))
        grouped_summary[name] = summarise(cross_validate(estimator, grid, X, y, groups, on_gpu))
        s = summary[name]
        print(
            f"{name:20s} accuracy {s['accuracy']['mean']:.3f}  ROC-AUC {s['roc_auc']['mean']:.3f}",
            flush=True,
        )

    chosen = choose(summary)
    print(f"Chosen: {chosen}")
    estimator, grid = models[chosen]
    search = tuned(estimator, grid, data.SEED).fit(X, y)
    final = getattr(search, "best_estimator_", search)

    X_test, y_test = test[data.INPUT_COLUMNS], test["survived"]
    p_test = final.predict_proba(X_test)[:, 1]
    p_rule = models["sex_rule"][0].fit(X, y).predict_proba(X_test)[:, 1]
    explanation = explain(final, X, X_test)
    importance = plot_importance(explanation.contributions, explanation.unit)

    report = {
        "data": {
            "passengers": len(df), "train": len(train), "test": len(test),
            "survival_rate": float(df["survived"].mean()),
            "missing": {c: int(df[c].isna().sum()) for c in ("age", "cabin", "embarked", "fare")},
        },
        "device": device,
        "cross_validation": summary,
        "cross_validation_tickets_kept_together": grouped_summary,
        "chosen_model": chosen,
        "chosen_params": getattr(search, "best_params_", {}),
        "test": {
            **score(y_test, p_test),
            "accuracy_95ci": bootstrap_interval(y_test, p_test, "accuracy"),
            "roc_auc_95ci": bootstrap_interval(y_test, p_test, "roc_auc"),
            "sex_rule": score(y_test, p_rule),
            "by_sex_and_class": slice_table(test, p_test),
        },
        "feature_importance": {k: float(v) for k, v in importance.items()},
        "xgboost_fit_seconds": {
            d: fit_seconds(models["xgboost"][0], X, y, d) for d in dict.fromkeys(["cpu", device])
        },
    }  # fmt: skip
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "background": X, "name": chosen}, MODEL_PATH)
    t = report["test"]
    print(f"Held-out test: accuracy {t['accuracy']:.3f}  ROC-AUC {t['roc_auc']:.3f}")
    return report
