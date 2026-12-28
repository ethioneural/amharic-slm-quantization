"""
metrics.py  —  analysis: accuracy + bootstrap CIs, paired Amharic−English degradation,
the degradation-curve figure, and the regression of degradation on tokenizer fertility.

Usage:
    python src/metrics.py --results results/ --out results/analysis
Reads all results/*.csv produced by run_eval.py (filename encodes the cell). Repeated runs of
the same cell are pooled. The degradation baseline is the HIGHEST-precision variant actually
present for each (model, task, language) — so it works for a GGUF-only sweep (no fp16), using
q8_0 as the anchor, just as it would use fp16 if that arm were run.
"""
from __future__ import annotations
import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

CELL_RE = re.compile(r"(?P<model>.+?)__(?P<precision>.+?)__(?P<task>.+?)__(?P<language>.+?)__run(?P<run>\d+)\.csv$")

# Precision quality rank (higher = less lossy). Baseline = max rank available per cell.
# The fertility→accuracy mechanism must be read at COMPARABLE model scale (else within-family
# size variation — e.g. qwen 0.5b/3b/7b share one tokenizer but span 22→45% — confounds it).
# These are one ~2–4B representative per distinct tokenizer family; 0.5b/7b are the size-effect points.
MECHANISM_MODELS = ["gemma2-2b", "qwen2.5-3b", "phi4-mini", "llama3.2-3b"]

PRECISION_RANK = {
    "fp16": 100, "bf16": 100, "int8": 80, "q8_0": 78, "q6_K": 60,
    "q5_K_M": 55, "q5_0": 52, "q4_K_M": 42, "nf4": 40, "q4_0": 38,
    "q3_K_M": 30, "q3_K_S": 28, "q2_K": 20,
}


def prec_rank(p):
    return PRECISION_RANK.get(p, 50)   # unknown precision → middle rank


def bootstrap_ci(correct, n_boot=2000, seed=0):
    """95% CI on accuracy via bootstrap over per-item correctness (0/1)."""
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, dtype=float)
    if len(correct) == 0:
        return (np.nan, np.nan, np.nan)
    means = [rng.choice(correct, size=len(correct), replace=True).mean() for _ in range(n_boot)]
    return float(correct.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_all(results_dir):
    """One row per (model, precision, task, language), POOLING per-item correctness across runs
    (runs are deterministic at temp 0, so pooling just tightens the CI without double-counting)."""
    cells = defaultdict(list)          # cell key -> list of correctness arrays
    latency = defaultdict(list)
    for path in glob.glob(os.path.join(results_dir, "*.csv")):
        m = CELL_RE.search(os.path.basename(path))
        if not m:
            continue
        df = pd.read_csv(path)
        if "correct" not in df:
            continue
        key = (m["model"], m["precision"], m["task"], m["language"])
        cells[key].append(df["correct"].values)
        if "latency_s" in df:
            latency[key].append(df["latency_s"].mean())
    rows = []
    for (model, precision, task, language), arrs in cells.items():
        correct = np.concatenate(arrs)
        acc, lo, hi = bootstrap_ci(correct)
        rows.append({"model": model, "precision": precision, "task": task, "language": language,
                     "n": len(correct), "runs": len(arrs), "acc": acc, "ci_lo": lo, "ci_hi": hi,
                     "prec_rank": prec_rank(precision),
                     "latency_s": float(np.mean(latency[(model, precision, task, language)] or [np.nan]))})
    return pd.DataFrame(rows)


def degradation_table(df):
    """Acc drop from the highest-precision variant available for each (model, task, language)."""
    base = (df.sort_values("prec_rank").groupby(["model", "task", "language"]).tail(1)
              [["model", "task", "language", "precision", "acc"]]
              .rename(columns={"precision": "baseline_precision", "acc": "acc_baseline"}))
    merged = df.merge(base, on=["model", "task", "language"], how="left")
    merged["degradation"] = merged["acc_baseline"] - merged["acc"]
    return merged


def amharic_vs_english_gap(deg):
    """Paired extra Amharic degradation = amh_degradation − eng_degradation, at every precision."""
    piv = deg.pivot_table(index=["model", "task", "precision", "prec_rank"], columns="language",
                          values="degradation").reset_index()
    if {"amharic", "english"}.issubset(piv.columns):
        piv["amh_minus_eng"] = piv["amharic"] - piv["english"]
    return piv.sort_values(["model", "task", "prec_rank"], ascending=[True, True, False])


def fertility_regression(gap, fertility_csv):
    """Regress Amharic-extra-degradation on tokenizer fertility ratio (the mechanism)."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        print("  (statsmodels missing — skipping regression)"); return None
    fert = pd.read_csv(fertility_csv)[["model", "amh_over_eng"]]
    gap = gap[gap.model.isin(MECHANISM_MODELS)]       # size-controlled (see MECHANISM_MODELS)
    d = gap.merge(fert, on="model", how="left").dropna(subset=["amh_minus_eng", "amh_over_eng"])
    if d["model"].nunique() < 3:
        print(f"  (need ≥3 models with fertility+gap; have {d['model'].nunique()} — skipping)"); return None
    res = smf.ols("amh_minus_eng ~ amh_over_eng", data=d).fit()
    print(res.summary())
    return res


def plot_degradation_curves(df, out_dir):
    """One figure per (model, task): accuracy vs precision (compression →), Amharic vs English."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib missing — skipping figures)"); return
    styles = {"english": ("#1f77b4", "o"), "amharic": ("#d62728", "s")}
    for (model, task), g in df.groupby(["model", "task"]):
        precs = g.drop_duplicates("precision").sort_values("prec_rank", ascending=False)["precision"].tolist()
        if len(precs) < 2 or g["language"].nunique() < 2:
            continue
        x = range(len(precs))
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for lang, (col, mk) in styles.items():
            sub = g[g.language == lang].set_index("precision").reindex(precs)
            if sub["acc"].isna().all():
                continue
            y = sub["acc"].values * 100
            lo = (sub["acc"] - sub["ci_lo"]).values * 100
            hi = (sub["ci_hi"] - sub["acc"]).values * 100
            ax.errorbar(x, y, yerr=[lo, hi], marker=mk, color=col, label=lang.capitalize(),
                        capsize=3, lw=2, ms=7)
        ax.set_xticks(list(x)); ax.set_xticklabels(precs)
        ax.set_xlabel("precision (more compression →)"); ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{model} on {task}: degradation under quantization", fontsize=11)
        ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(bottom=-3)
        fig.tight_layout()
        p = os.path.join(out_dir, f"degradation_curve_{model}__{task}.png")
        fig.savefig(p, dpi=150); plt.close(fig)
        print(f"  wrote {p}")


def plot_fertility_vs_accuracy(df, fertility_csv, out_dir):
    """Fig 3 (mechanism): baseline Amharic accuracy vs tokenizer fertility, across model families,
    ONE figure per task. Baseline = highest-precision cell per (model, language). English for contrast."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib missing — skipping figure)"); return None
    if not os.path.exists(fertility_csv):
        return None
    fert = pd.read_csv(fertility_csv)[["model", "amh_over_eng"]].drop_duplicates()
    df = df[df.model.isin(MECHANISM_MODELS)]          # size-controlled: one ~2–4B model per family
    results = {}
    for task, g in df.groupby("task"):
        # baseline = highest-precision cell per (model, language) WITHIN this task
        base = g.sort_values("prec_rank").groupby(["model", "language"]).tail(1)
        piv = base.pivot_table(index="model", columns="language", values="acc")
        m = piv.merge(fert, left_index=True, right_on="model").dropna(subset=["amh_over_eng"])
        if "amharic" not in m or len(m) < 3:
            print(f"  ({task}: need ≥3 families with fertility+amharic; have {len(m)} — skipping)")
            continue
        m = m.sort_values("amh_over_eng")
        r = float(np.corrcoef(m["amh_over_eng"], m["amharic"])[0, 1])
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.plot(m["amh_over_eng"], m["amharic"] * 100, "s-", color="#d62728", ms=9, label="Amharic")
        if "english" in m:
            ax.plot(m["amh_over_eng"], m["english"] * 100, "o--", color="#1f77b4", ms=8, label="English")
        for _, row in m.iterrows():
            ax.annotate(row["model"], (row["amh_over_eng"], row["amharic"] * 100),
                        textcoords="offset points", xytext=(6, 6), fontsize=8)
        ax.set_xlabel("tokenizer fertility (Amharic/English tokens-per-word)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Mechanism ({task}): fertility predicts Amharic accuracy (r={r:.2f})", fontsize=10)
        ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 80)
        fig.tight_layout()
        p = os.path.join(out_dir, f"fertility_vs_amharic_accuracy__{task}.png")
        fig.savefig(p, dpi=150); plt.close(fig)
        print(f"  wrote {p}  (Pearson r = {r:.3f}, n={len(m)} families)")
        results[task] = r
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--fertility", default="results/tokenizer_fertility.csv")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_all(args.results)
    if df.empty:
        raise SystemExit("no result CSVs yet — run run_eval.py first.")
    df.to_csv(os.path.join(args.out, "accuracy_by_cell.csv"), index=False)

    deg = degradation_table(df)
    deg.to_csv(os.path.join(args.out, "degradation.csv"), index=False)

    gap = amharic_vs_english_gap(deg)
    gap.to_csv(os.path.join(args.out, "amharic_vs_english_gap.csv"), index=False)
    print("\n=== Extra Amharic degradation vs English (baseline = highest precision per cell) ===")
    print(gap.to_string(index=False))

    print("\n=== Degradation-curve figures ===")
    plot_degradation_curves(df, args.out)

    print("\n=== Fig 3: tokenizer fertility vs baseline Amharic accuracy (the mechanism) ===")
    plot_fertility_vs_accuracy(df, args.fertility, args.out)

    if os.path.exists(args.fertility):
        print("\n=== Regression: extra Amharic degradation ~ tokenizer fertility ===")
        fertility_regression(gap, args.fertility)


if __name__ == "__main__":
    main()
