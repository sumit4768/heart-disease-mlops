"""Exploratory data analysis: writes all figures to reports/figures/.

Run:  python -m heart.eda
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from heart import config  # noqa: E402
from heart.data import clean, load_raw, missing_report  # noqa: E402

PALETTE = {0: "#4C9F70", 1: "#C8553D"}
LABELS = {0: "No disease", 1: "Disease"}

CATEGORY_NAMES = {
    "cp": {1: "Typical", 2: "Atypical", 3: "Non-anginal", 4: "Asymptomatic"},
    "thal": {3: "Normal", 6: "Fixed", 7: "Reversible"},
    "slope": {1: "Up", 2: "Flat", 3: "Down"},
    "sex": {0: "Female", 1: "Male"},
    "exang": {0: "No", 1: "Yes"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
}


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "axes.titleweight": "bold"})


def _save(fig, name: str, out: Path) -> Path:
    path = out / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def class_balance(df, out):
    counts = df[config.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar([LABELS[i] for i in counts.index], counts.values, color=[PALETTE[i] for i in counts.index])
    for b, v in zip(bars, counts.values, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v} ({v / len(df):.0%})", ha="center")
    ax.set_title("Class balance")
    ax.set_ylabel("Patients")
    ax.set_ylim(0, counts.max() * 1.15)
    return _save(fig, "01_class_balance.png", out)


def missing_values(raw, out):
    miss = raw.isna().sum()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    colors = ["#C8553D" if m else "#B8C4CC" for m in miss.values]
    ax.bar(miss.index, miss.values, color=colors)
    for i, m in enumerate(miss.values):
        if m:
            ax.text(i, m + 0.1, str(m), ha="center", fontweight="bold")
    ax.set_title("Missing values per column (raw file, '?' markers)")
    ax.set_ylabel("Missing rows")
    ax.set_ylim(0, max(miss.max(), 1) * 1.4)
    plt.setp(ax.get_xticklabels(), rotation=45)
    return _save(fig, "02_missing_values.png", out)


def histograms(df, out):
    cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(1, len(cols), figsize=(18, 3.6))
    for ax, col in zip(axes, cols, strict=True):
        for cls in (0, 1):
            sns.histplot(
                df.loc[df[config.TARGET] == cls, col].dropna(),
                ax=ax,
                kde=True,
                color=PALETTE[cls],
                label=LABELS[cls],
                stat="density",
                alpha=0.45,
                bins=18,
            )
        ax.set_title(col)
        ax.set_xlabel(config.FEATURE_DESCRIPTIONS[col].split("(")[0].strip(), fontsize=8)
    axes[0].legend()
    fig.suptitle("Distributions of continuous features by outcome", fontweight="bold", y=1.04)
    return _save(fig, "03_histograms.png", out)


def correlation(df, out):
    corr = df.astype(float).corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        square=True,
        cbar_kws={"shrink": 0.7},
        ax=ax,
    )
    ax.set_title("Spearman correlation matrix (incl. target)")
    return _save(fig, "04_correlation_heatmap.png", out), corr[config.TARGET].drop(config.TARGET)


def categorical_rates(df, out):
    cols = ["cp", "thal", "ca", "slope", "exang", "sex"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flat, cols, strict=True):
        tab = df.groupby(col)[config.TARGET].agg(["mean", "size"]).reset_index()
        names = [CATEGORY_NAMES.get(col, {}).get(int(v), str(v)) for v in tab[col]]
        bars = ax.bar(names, tab["mean"], color=plt.cm.RdYlGn_r(tab["mean"]))
        for b, (m, n) in zip(bars, zip(tab["mean"], tab["size"], strict=True), strict=True):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.0%}\nn={n}", ha="center", fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.tick_params(axis="x", labelsize=9)
        ax.set_title(f"{col}: disease rate")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle("Disease prevalence within each category", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "05_categorical_disease_rate.png", out)


def relationships(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for cls in (0, 1):
        sub = df[df[config.TARGET] == cls]
        axes[0].scatter(sub["age"], sub["thalach"], c=PALETTE[cls], label=LABELS[cls], alpha=0.7, s=28)
    ages = np.linspace(28, 78, 50)
    axes[0].plot(ages, 220 - ages, "--", color="grey", label="220 - age")
    axes[0].set_xlabel("Age")
    axes[0].set_ylabel("Max heart rate (thalach)")
    axes[0].set_title("Max heart rate vs age")
    axes[0].legend()
    sns.boxplot(data=df, x="cp", y="oldpeak", hue=config.TARGET, palette=PALETTE, ax=axes[1])
    axes[1].set_xticks(range(4), [CATEGORY_NAMES["cp"][i] for i in range(1, 5)])
    axes[1].set_title("ST depression by chest-pain type")
    handles, _ = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, [LABELS[0], LABELS[1]], title="")
    return _save(fig, "06_feature_relationships.png", out)


def outliers(df, out):
    cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    z = df[cols].apply(lambda s: (s - s.mean()) / s.std())
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=z, ax=ax, color="#9FB7C9")
    ax.set_title("Standardised continuous features (outlier check)")
    ax.set_ylabel("z-score")
    return _save(fig, "07_outliers_boxplot.png", out)


def run(out: Path = config.FIGURES_DIR) -> dict:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    df = clean(raw)
    class_balance(df, out)
    missing_values(raw.drop(columns=["num"]), out)
    histograms(df, out)
    _, target_corr = correlation(df, out)
    categorical_rates(df, out)
    relationships(df, out)
    outliers(df, out)

    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "positive_rate": round(float(df[config.TARGET].mean()), 4),
        "missing": missing_report(df)["missing"].to_dict(),
        "target_correlation_spearman": target_corr.round(3).sort_values(key=abs, ascending=False).to_dict(),
        "describe": df[["age", "trestbps", "chol", "thalach", "oldpeak"]].describe().round(2).to_dict(),
    }
    (config.REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    s = run()
    print(json.dumps({k: s[k] for k in ("rows", "positive_rate", "missing")}, indent=2))
    print("Top correlations with target:", list(s["target_correlation_spearman"].items())[:6])
