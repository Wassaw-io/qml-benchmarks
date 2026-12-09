"""Run reproducible multi-seed benchmarks, save JSON results, and render dark-theme figures."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qsvm_mod = _load_module("qsvm_fraud_benchmark", "01_quantum_kernel_fraud/qsvm_fraud_benchmark.py")
kta_mod = _load_module("kta_qualifier", "01_quantum_kernel_fraud/kta_qualifier.py")
cqm_mod = _load_module(
    "cqm_budget_feature_selection",
    "02_cqm_budget_feature_selection/cqm_budget_feature_selection.py",
)

# Palette matching wassaw.io style.css and viz.css
BG = "#0c0e10"
SURFACE = "#14171a"
BORDER = "#262c31"
TEXT = "#e9ecef"
MUTED = "#99a3ab"
ACCENT = "#8ec7c1"
S1 = "#3987e5"
S2 = "#d95926"
S3 = "#199e70"
S4 = "#c98500"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.grid(color=BORDER, linestyle="-", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def run_all_experiments(n_seeds: int = 10) -> dict:
    sample_sizes = [60, 120, 200, 320, 500]
    print("Running Case Study 1: Synthetic N-crossover curve...")
    crossover = qsvm_mod.run_crossover_curve(sample_sizes=sample_sizes, n_seeds=n_seeds)

    print("Running Case Study 1: Breast Cancer (N=120, PCA-4) negative control...")
    bc_qsvm = qsvm_mod.run_multiseed_benchmark(
        dataset="breast_cancer", n_samples=120, n_seeds=n_seeds
    )

    print("Running KTA pre-screening on synthetic & Breast Cancer...")
    X_syn, y_syn, _ = kta_mod.load_data(dataset="synthetic", max_rows=120, seed=42)
    X_syn_s = MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2)).fit_transform(X_syn)
    syn_kta = kta_mod.score_kta(X_syn_s, y_syn)

    X_bc, y_bc, _ = kta_mod.load_data(dataset="breast_cancer", max_rows=120, seed=42)
    X_bc_s, _ = qsvm_mod.preprocess_fold(X_bc, X_bc, use_pca4=True, seed=42)
    bc_kta = kta_mod.score_kta(X_bc_s, y_bc)

    print("Running Case Study 2: Synthetic churn (10 seeds)...")
    churn_summary = cqm_mod.run_multiseed_benchmark(dataset="synthetic", n_seeds=n_seeds)

    print("Running Case Study 2: Breast Cancer costed (10 seeds)...")
    bc_cqm_summary = cqm_mod.run_multiseed_benchmark(dataset="breast_cancer", n_seeds=n_seeds)

    return {
        "n_seeds": n_seeds,
        "case_study_1": {
            "synthetic_crossover": {str(k): v for k, v in crossover.items()},
            "breast_cancer_n120": bc_qsvm,
            "kta_synthetic": {
                "rbf": syn_kta[0],
                "zz": syn_kta[1],
                "lift": syn_kta[2],
                "verdict": syn_kta[3],
            },
            "kta_breast_cancer": {
                "rbf": bc_kta[0],
                "zz": bc_kta[1],
                "lift": bc_kta[2],
                "verdict": bc_kta[3],
            },
        },
        "case_study_2": {
            "synthetic_churn": churn_summary,
            "breast_cancer_costed": bc_cqm_summary,
        },
    }


def plot_qsvm_crossover(results: dict, out_path: Path) -> None:
    cs1 = results["case_study_1"]
    crossover = cs1["synthetic_crossover"]
    ns = sorted(int(k) for k in crossover.keys())

    series_cfg = [
        ("Quantum SVM (ZZ-Map)", S1, "-o"),
        ("Classical SVM (RBF, CV)", S3, "-s"),
        ("Random Forest", S4, "-^"),
        ("Logistic Regression", S2, "--d"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=BG)
    _style_ax(ax1)
    _style_ax(ax2)

    for name, color, fmt in series_cfg:
        means = np.array([crossover[str(n)][name]["acc_mean"] for n in ns])
        stds = np.array([crossover[str(n)][name]["acc_std"] for n in ns])
        ax1.plot(ns, means, fmt, color=color, linewidth=2.0, markersize=5, label=name)
        ax1.fill_between(ns, np.clip(means - stds, 0, 1), np.clip(means + stds, 0, 1), color=color, alpha=0.14)

    ax1.axhline(0.5, color=BORDER, linestyle=":", linewidth=1.2)
    ax1.set_title("Synthetic ZZ-Separable: Sample-Size (N) Crossover", fontsize=11, pad=10)
    ax1.set_xlabel("Training + Test Sample Size (N)")
    ax1.set_ylabel("Test Accuracy (10 seeds, mean ± 1 SD)")
    ax1.set_ylim(0.35, 1.03)
    ax1.set_xticks(ns)
    ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)

    # Panel 2: N=120 Synthetic vs Breast Cancer (PCA-4)
    syn120 = crossover["120"]
    bc120 = cs1["breast_cancer_n120"]
    models = [
        "Logistic Regression",
        "Classical SVM (RBF, CV)",
        "Random Forest",
        "Quantum SVM (ZZ-Map)",
    ]
    short_labels = ["LogReg", "RBF SVM\n(CV)", "Random\nForest", "ZZ-Map\nqSVM"]
    x = np.arange(len(models))
    width = 0.36

    syn_m = [syn120[m]["acc_mean"] for m in models]
    syn_s = [syn120[m]["acc_std"] for m in models]
    bc_m = [bc120[m]["acc_mean"] for m in models]
    bc_s = [bc120[m]["acc_std"] for m in models]

    ax2.bar(
        x - width / 2,
        syn_m,
        width,
        yerr=syn_s,
        capsize=3,
        color=S1,
        edgecolor=BG,
        label="Synthetic Parity (N=120)",
        error_kw={"ecolor": TEXT, "elinewidth": 1.0},
    )
    ax2.bar(
        x + width / 2,
        bc_m,
        width,
        yerr=bc_s,
        capsize=3,
        color=S2,
        edgecolor=BG,
        label="Breast Cancer PCA-4 (N=120)",
        error_kw={"ecolor": TEXT, "elinewidth": 1.0},
    )

    kta_s = cs1["kta_synthetic"]
    kta_b = cs1["kta_breast_cancer"]
    v_s = kta_s["verdict"].split(" — ")[0]
    v_b = kta_b["verdict"].split(" — ")[0]
    kta_box = (
        f"Centered KTA Pre-Screen:\n"
        f"• Synthetic: ZZ={kta_s['zz']:.3f} vs RBF={kta_s['rbf']:.3f} ({kta_s['lift']:+.3f} → {v_s})\n"
        f"• Breast Cancer: ZZ={kta_b['zz']:.3f} vs RBF={kta_b['rbf']:.3f} ({kta_b['lift']:+.3f} → {v_b})"
    )
    ax2.text(
        0.03,
        0.04,
        kta_box,
        transform=ax2.transAxes,
        fontsize=7.8,
        color=TEXT,
        family="monospace",
        bbox={"facecolor": BG, "edgecolor": BORDER, "boxstyle": "round,pad=0.45", "alpha": 0.92},
    )

    ax2.set_title("N=120: Inductive-Bias Match vs. Negative Control", fontsize=11, pad=10)
    ax2.set_ylabel("Test Accuracy (10 seeds, mean ± 1 SD)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, color=TEXT, fontsize=8.5)
    ax2.set_ylim(0.0, 1.08)
    ax2.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def plot_cqm_pareto(results: dict, out_path: Path) -> None:
    churn = results["case_study_2"]["synthetic_churn"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6), facecolor=BG)
    _style_ax(ax)

    style_map = {
        "Lasso (L1 Top-K)": (S2, "o", (-18, 12)),
        "Greedy Forward (Top-K)": (S4, "s", (12, -16)),
        "mRMR Unconstrained (MILP)": (MUTED, "^", (12, 8)),
        "mRMR Budget CQM (Local SA)": (S1, "D", (12, -14)),
        "mRMR Budget Exact (MILP)": (S3, "*", (-160, 12)),
    }

    y_vals = [m["auc_mean"] for m in churn.values()]
    y_stds = [m["auc_std"] for m in churn.values()]
    min_y = min(v - s for v, s in zip(y_vals, y_stds))
    max_y = max(v + s for v, s in zip(y_vals, y_stds))

    for name, m in churn.items():
        color, marker, offset = style_map.get(name, (ACCENT, "o", (8, 6)))
        msize = 12 if marker == "*" else 8
        ax.errorbar(
            m["cost_mean"],
            m["auc_mean"],
            xerr=m["cost_std"],
            yerr=m["auc_std"],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.1,
            capsize=3,
            markersize=msize,
            zorder=4,
            label=f"{name} (${m['cost_mean']:.0f}, AUC {m['auc_mean']:.3f})",
        )
        ax.annotate(
            name,
            (m["cost_mean"], m["auc_mean"]),
            textcoords="offset points",
            xytext=offset,
            fontsize=8.2,
            color=TEXT,
        )

    ax.axvline(500, color=ACCENT, linestyle="--", linewidth=1.5, zorder=2, label="Hard Budget Cap ($500/mo)")
    ax.axvspan(0, 500, color=ACCENT, alpha=0.05, zorder=1)

    ax.set_title("Synthetic Churn (P=60, K=5): ROC-AUC vs. Monthly Data Spend", fontsize=11, pad=10)
    ax.set_xlabel("Monthly Feature Acquisition Cost ($/mo, 10 seeds ± 1 SD)")
    ax.set_ylabel("Test ROC-AUC (10 seeds ± 1 SD)")
    ax.set_xlim(150, 1450)
    ax.set_ylim(max(0.5, min_y - 0.04), min(1.01, max_y + 0.035))
    ax.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=7.8)

    fig.tight_layout(pad=1.5)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def main() -> None:
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)

    results = run_all_experiments(n_seeds=10)
    out_json = ROOT / "results" / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_json}")

    fig1 = ROOT / "figures" / "qsvm_crossover.png"
    fig2 = ROOT / "figures" / "cqm_budget_pareto.png"
    plot_qsvm_crossover(results, fig1)
    plot_cqm_pareto(results, fig2)
    print(f"Saved figures: {fig1}, {fig2}")


if __name__ == "__main__":
    main()
