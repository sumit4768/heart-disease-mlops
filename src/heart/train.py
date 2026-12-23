"""Train, tune, evaluate and track candidate models with MLflow.

Run:  python -m heart.train            (all models)
      python -m heart.train --quick    (small search grids, used in CI)

For each model family a hyper-parameter search runs with stratified 5-fold CV
on the training split. Every candidate is logged as a nested MLflow run; the
parent run holds the best parameters, CV and hold-out metrics, plots and the
fitted pipeline. The champion (best mean CV ROC-AUC - the test set is NOT used
for selection) is registered in the MLflow Model Registry and exported to
models/model.joblib for serving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import time
from datetime import UTC, datetime

import joblib
import matplotlib

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from xgboost import XGBClassifier  # noqa: E402

from heart import config  # noqa: E402
from heart.data import clean, load_raw, split_xy  # noqa: E402
from heart.features import build_pipeline  # noqa: E402

logger = logging.getLogger("heart.train")
# Types reviewed and trusted for skops serialisation of the models WE train.
TRUSTED_TYPES = [
    "heart.features.HeartFeatureEngineer",
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def model_specs(quick: bool = False) -> dict:
    """Search spaces. ``quick`` shrinks them so CI finishes in seconds."""
    rs = config.RANDOM_STATE
    specs = {
        "logistic_regression": {
            "estimator": LogisticRegression(max_iter=5000, solver="liblinear", random_state=rs),
            "search": "grid",
            "params": {
                "model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
                "model__l1_ratio": [0.0, 1.0],  # 0 = L2 (ridge), 1 = L1 (lasso)
                "model__class_weight": [None, "balanced"],
            },
        },
        "random_forest": {
            "estimator": RandomForestClassifier(random_state=rs, n_jobs=-1),
            "search": "random",
            "n_iter": 30,
            "params": {
                "model__n_estimators": randint(100, 500),
                "model__max_depth": [3, 4, 5, 6, 8, None],
                "model__min_samples_leaf": randint(1, 10),
                "model__max_features": ["sqrt", "log2", 0.5],
                "model__class_weight": [None, "balanced"],
            },
        },
        "xgboost": {
            "estimator": XGBClassifier(random_state=rs, eval_metric="logloss", n_jobs=2, tree_method="hist"),
            "search": "random",
            "n_iter": 30,
            "params": {
                "model__n_estimators": randint(50, 400),
                "model__max_depth": randint(2, 6),
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.5, 0.5),
                "model__min_child_weight": randint(1, 8),
                "model__reg_lambda": loguniform(0.1, 10),
            },
        },
    }
    if quick:
        specs["logistic_regression"]["params"] = {"model__C": [0.1, 1.0], "model__l1_ratio": [0.0]}
        for name in ("random_forest", "xgboost"):
            specs[name]["n_iter"] = 3
    return specs


def evaluate(pipe, X, y) -> dict:
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


def plot_roc(pipe, X, y, name):
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_estimator(pipe, X, y, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_title(f"ROC curve (hold-out) - {name}")
    return fig


def plot_confusion(pipe, X, y, name):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        pipe, X, y, display_labels=["No disease", "Disease"], cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"Confusion matrix - {name}")
    return fig


def plot_importance(pipe, name):
    model = pipe.named_steps["model"]
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        values, label = model.feature_importances_, "importance"
    elif hasattr(model, "coef_"):
        values, label = model.coef_.ravel(), "coefficient"
    else:
        return None
    s = pd.Series(values, index=names).sort_values(key=np.abs).tail(15)
    fig, ax = plt.subplots(figsize=(6, 5))
    s.plot.barh(ax=ax, color=["#C8553D" if v > 0 else "#4C9F70" for v in s])
    ax.set_title(f"Top features ({label}) - {name}")
    return fig


def log_candidates(search, name: str) -> None:
    """One nested MLflow run per hyper-parameter candidate."""
    res = pd.DataFrame(search.cv_results_)
    for i, row in res.iterrows():
        with mlflow.start_run(run_name=f"{name}-cand-{i:02d}", nested=True):
            mlflow.set_tag("candidate_of", name)
            mlflow.log_params({k.replace("model__", ""): v for k, v in row["params"].items()})
            mlflow.log_metrics(
                {f"cv_{m}_mean": float(row[f"mean_test_{m}"]) for m in SCORING}
                | {
                    "cv_roc_auc_std": float(row["std_test_roc_auc"]),
                    "rank_roc_auc": int(row["rank_test_roc_auc"]),
                }
            )


def train_one(name, spec, X_train, y_train, X_test, y_test, cv, data_md5) -> dict:
    pipe = build_pipeline(spec["estimator"])
    common = dict(scoring=SCORING, refit="roc_auc", cv=cv, n_jobs=-1, return_train_score=False)
    if spec["search"] == "grid":
        search = GridSearchCV(pipe, spec["params"], **common)
    else:
        search = RandomizedSearchCV(
            pipe, spec["params"], n_iter=spec["n_iter"], random_state=config.RANDOM_STATE, **common
        )

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(
            {"model_family": name, "search": spec["search"], "data_md5": data_md5, "stage": "tuning"}
        )
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0
        best = search.best_estimator_
        i = search.best_index_
        res = search.cv_results_
        cv_metrics = {f"cv_{m}_mean": float(res[f"mean_test_{m}"][i]) for m in SCORING}
        cv_metrics |= {f"cv_{m}_std": float(res[f"std_test_{m}"][i]) for m in SCORING}
        test_metrics = {f"test_{k}": v for k, v in evaluate(best, X_test, y_test).items()}

        mlflow.log_params({k.replace("model__", ""): v for k, v in search.best_params_.items()})
        mlflow.log_params(
            {
                "cv_folds": cv.get_n_splits(),
                "n_candidates": len(res["params"]),
                "n_train": len(X_train),
                "n_test": len(X_test),
            }
        )
        mlflow.log_metrics(cv_metrics | test_metrics | {"fit_seconds": fit_seconds})

        for fig_fn, fname in ((plot_roc, "roc_curve.png"), (plot_confusion, "confusion_matrix.png")):
            fig = fig_fn(best, X_test, y_test, name)
            mlflow.log_figure(fig, f"plots/{fname}")
            plt.close(fig)
        fig = plot_importance(best, name)
        if fig is not None:
            mlflow.log_figure(fig, "plots/feature_importance.png")
            plt.close(fig)
        mlflow.log_table(pd.DataFrame(res).drop(columns=["params"]).astype(str), "cv_results.json")

        signature = infer_signature(X_train, best.predict_proba(X_train))
        info = mlflow.sklearn.log_model(
            best,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
            # Ship our package with the model so it loads without the repo,
            # and whitelist our own transformer for skops serialisation.
            code_paths=[str(config.ROOT / "src" / "heart")],
            skops_trusted_types=TRUSTED_TYPES,
        )
        log_candidates(search, name)

        logger.info(
            "%-20s cv_roc_auc=%.4f test_roc_auc=%.4f (%.1fs)",
            name,
            cv_metrics["cv_roc_auc_mean"],
            test_metrics["test_roc_auc"],
            fit_seconds,
        )
        return {
            "name": name,
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "estimator": best,
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            **cv_metrics,
            **test_metrics,
        }


def comparison_plot(results, X_test, y_test):
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in results:
        proba = r["estimator"].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, lw=2, label=f"{r['name']} (AUC={r['test_roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Hold-out ROC - model comparison")
    ax.legend(loc="lower right")
    return fig


def main(quick: bool = False) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    df = clean(load_raw())
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    data_md5 = hashlib.md5(config.RAW_PATH.read_bytes()).hexdigest()
    logger.info("train=%d test=%d positives=%.1f%%", len(X_train), len(X_test), 100 * y.mean())

    results = [
        train_one(n, s, X_train, y_train, X_test, y_test, cv, data_md5) for n, s in model_specs(quick).items()
    ]
    champion = max(results, key=lambda r: r["cv_roc_auc_mean"])

    # Comparison artefacts (also logged to a summary run).
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table = (
        pd.DataFrame(
            [
                {k: v for k, v in r.items() if k not in ("estimator", "best_params", "model_uri")}
                for r in results
            ]
        )
        .set_index("name")
        .round(4)
    )
    table.to_csv(config.REPORTS_DIR / "model_comparison.csv")
    fig = comparison_plot(results, X_test, y_test)
    fig.savefig(config.FIGURES_DIR / "08_model_comparison_roc.png", dpi=150, bbox_inches="tight")
    champion_figs = {
        "09_champion_confusion.png": plot_confusion(champion["estimator"], X_test, y_test, champion["name"]),
        "10_champion_importance.png": plot_importance(champion["estimator"], champion["name"]),
    }
    for fname, f in champion_figs.items():
        if f is not None:
            f.savefig(config.FIGURES_DIR / fname, dpi=150, bbox_inches="tight")
            plt.close(f)

    with mlflow.start_run(run_name="model-comparison"):
        mlflow.set_tags({"stage": "selection", "champion": champion["name"]})
        mlflow.log_figure(fig, "plots/model_comparison_roc.png")
        mlflow.log_artifact(str(config.REPORTS_DIR / "model_comparison.csv"))
        mlflow.log_metric("champion_cv_roc_auc", champion["cv_roc_auc_mean"])
    plt.close(fig)

    # Register champion and export it for the API.
    version = None
    try:
        mv = mlflow.register_model(champion["model_uri"], config.REGISTERED_MODEL_NAME)
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, "champion", mv.version)
        version = mv.version
    except Exception as exc:  # registry needs a DB backend; file store is fine without it
        logger.warning("Model registry unavailable (%s); skipping registration", exc)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion["estimator"], config.MODEL_PATH)
    metadata = {
        "model_name": champion["name"],
        "model_version": f"{champion['name']}-v{version or 'local'}",
        "registry_version": version,
        "mlflow_run_id": champion["run_id"],
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "best_params": {
            k: (v.item() if hasattr(v, "item") else v) for k, v in champion["best_params"].items()
        },
        "metrics": {k: round(float(v), 4) for k, v in champion.items() if k.startswith(("cv_", "test_"))},
        "features": config.INPUT_FEATURES,
        # Training-data ranges: the API flags inputs outside them (simple drift signal).
        "feature_ranges": {
            c: [float(X_train[c].min()), float(X_train[c].max())] for c in config.INPUT_FEATURES
        },
        "threshold": 0.5,
        "data_md5": data_md5,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "quick_mode": quick,
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str))
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(metadata["metrics"], indent=2))
    print(
        "\n"
        + table[
            [
                "cv_roc_auc_mean",
                "cv_roc_auc_std",
                "test_accuracy",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_roc_auc",
            ]
        ].to_string()
    )
    print(f"\nChampion: {champion['name']} -> {config.MODEL_PATH}")
    return metadata


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny search grids (CI)")
    main(quick=ap.parse_args().quick)
