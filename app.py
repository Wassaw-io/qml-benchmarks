"""Interactive explorer for Case Study 1 (ZZ-qSVM + KTA) and Case Study 2 (CQM vs MILP).

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent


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

st.set_page_config(page_title="QML Benchmarks | wassaw.io", layout="wide")
st.title("Quantum & Quantum-Inspired ML Benchmarks")
st.caption(
    "Controlled synthetic studies of kernel inductive bias and constrained combinatorial "
    "feature selection, with real-data negative controls and exact classical baselines."
)

tab1, tab2 = st.tabs(
    [
        "1. ZZ-Feature-Map qSVM & KTA Pre-Screening",
        "2. Budget-Constrained mRMR (CQM vs. Exact MILP)",
    ]
)


@st.cache_data(show_spinner=False)
def cached_qsvm(dataset: str, n_samples: int, noise_std: float, seed: int):
    use_pca4 = dataset == "breast_cancer"
    if dataset == "synthetic":
        X, y = qsvm_mod.generate_parity_data(n_samples=n_samples, noise_std=noise_std, seed=seed)
        X_kta = MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2)).fit_transform(X)
    else:
        X, y = qsvm_mod.load_breast_cancer_4d(n_samples=n_samples, seed=seed)
        X_kta, _ = qsvm_mod.preprocess_fold(X, X, use_pca4=True, seed=seed)

    kta_rbf, kta_q, lift, verdict = kta_mod.score_kta(X_kta, y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    split_res = qsvm_mod.evaluate_split(
        X_train, X_test, y_train, y_test, use_pca4=use_pca4, seed=seed
    )
    rows = [
        {"Model": name, "Accuracy": vals["accuracy"], "F1-Score": vals["f1"]}
        for name, vals in split_res.items()
    ]
    return pd.DataFrame(rows), kta_rbf, kta_q, lift, verdict


@st.cache_data(show_spinner=False)
def cached_cqm(dataset: str, n_samples: int, n_features: int, k_features: int, budget_units: int, seed: int):
    res = cqm_mod.evaluate_single_seed(
        dataset=dataset,
        n_samples=n_samples,
        n_features=n_features,
        k_features=k_features,
        budget_units=budget_units,
        seed=seed,
    )
    rows = []
    for name, m in res.items():
        rows.append(
            {
                "Method": name,
                "ROC-AUC": m["auc"],
                "Monthly Cost ($)": m["monthly_cost"],
                "AUC Lift / $100": m["lift_per_100"],
                "Compliant": "Yes" if m["compliant"] else "No",
                "Solver Time (ms)": None if m["elapsed_sec"] is None else round(m["elapsed_sec"] * 1000, 1),
            }
        )
    return pd.DataFrame(rows)


with tab1:
    col_ctrl, col_out = st.columns([1, 2.4], gap="large")
    with col_ctrl:
        st.subheader("Parameters")
        ds1 = st.selectbox("Dataset", ["synthetic", "breast_cancer"], key="ds1")
        n_samples_1 = st.slider("Sample Size (N)", 60, 400, 120, step=20)
        noise_1 = st.slider("Label Noise (synthetic only)", 0.01, 0.25, 0.05, step=0.01)
        seed_1 = int(st.number_input("Random Seed", value=42, step=1, key="seed1"))
        run_1 = st.button("Run qSVM Benchmark", type="primary", use_container_width=True)

    with col_out:
        if run_1 or "qsvm_cache" not in st.session_state:
            with st.spinner("Computing ZZ-Feature Map kernel and baselines..."):
                st.session_state["qsvm_cache"] = cached_qsvm(ds1, n_samples_1, noise_1, seed_1)

        df1, kta_rbf, kta_q, lift, verdict = st.session_state["qsvm_cache"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Classical RBF KTA", f"{kta_rbf:.3f}")
        c2.metric("Quantum ZZ-Map KTA", f"{kta_q:.3f}", delta=f"{lift:+.3f}")
        c3.metric("KTA Pre-Screen", verdict.split(" — ")[0])

        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        colors = ["#3987e5" if "Quantum" in m else "#64748b" for m in df1["Model"]]
        ax.barh(df1["Model"], df1["Accuracy"], color=colors)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Test Accuracy")
        for i, v in enumerate(df1["Accuracy"]):
            ax.text(v + 0.015, i, f"{v:.1%}", va="center")
        plt.tight_layout()
        st.pyplot(fig)
        st.dataframe(df1.style.format({"Accuracy": "{:.3f}", "F1-Score": "{:.3f}"}), use_container_width=True)


with tab2:
    col_ctrl2, col_out2 = st.columns([1, 2.4], gap="large")
    with col_ctrl2:
        st.subheader("Constraints")
        ds2 = st.selectbox("Dataset", ["synthetic", "breast_cancer"], key="ds2")
        budget_dollars = st.slider("Monthly API Budget Cap ($)", 200, 1000, 500, step=100)
        k_feat = st.slider("Feature Count (K)", 3, 7, 5, step=1)
        p_feat = st.slider("Total Features (P, synthetic)", 30, 80, 60, step=10)
        n_samples_2 = st.slider("Sample Size (N, synthetic)", 120, 240, 180, step=20)
        seed_2 = int(st.number_input("Random Seed", value=42, step=1, key="seed2"))
        run_2 = st.button("Run Budget Optimization", type="primary", use_container_width=True)

    with col_out2:
        if run_2 or "cqm_cache" not in st.session_state:
            with st.spinner("Solving CQM (Simulated Annealing) and Exact MILP..."):
                st.session_state["cqm_cache"] = (
                    cached_cqm(ds2, n_samples_2, p_feat, k_feat, budget_dollars // 100, seed_2),
                    budget_dollars,
                )

        df2, cap = st.session_state["cqm_cache"]
        fig2, ax2 = plt.subplots(figsize=(7.2, 3.4))
        palette = ["#d95926", "#c98500", "#64748b", "#3987e5", "#199e70"]
        ax2.scatter(df2["Monthly Cost ($)"], df2["ROC-AUC"], s=110, c=palette[: len(df2)], zorder=3)
        ax2.axvline(cap, color="#8ec7c1", linestyle="--", linewidth=1.4, label=f"Budget Cap (${cap})")
        for _, r in df2.iterrows():
            ax2.annotate(
                r["Method"],
                (r["Monthly Cost ($)"], r["ROC-AUC"]),
                textcoords="offset points",
                xytext=(8, 4),
                fontsize=8.5,
            )
        ax2.set_xlabel("Monthly Feature Acquisition Cost ($)")
        ax2.set_ylabel("Test ROC-AUC")
        ax2.legend()
        ax2.grid(alpha=0.25)
        plt.tight_layout()
        st.pyplot(fig2)
        st.dataframe(
            df2.style.format({"ROC-AUC": "{:.3f}", "Monthly Cost ($)": "${:,.0f}", "AUC Lift / $100": "{:.3f}"}),
            use_container_width=True,
        )
