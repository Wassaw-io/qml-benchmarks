"""Kernel-Target Alignment (KTA) Qualification Tool.

Scores a binary classification dataset (synthetic parity data, the scikit-learn
Breast Cancer dataset, or a user-supplied CSV with <= 8 numeric features) by
comparing Centered Kernel-Target Alignment between a classical RBF kernel and
a 2-layer ZZ-Feature Map quantum kernel.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import MinMaxScaler

# Allow running both as `python 01_quantum_kernel_fraud/kta_qualifier.py` and via import
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from qsvm_fraud_benchmark import (  # noqa: E402
    build_kernel_fn,
    generate_parity_data,
    get_device,
    load_breast_cancer_4d,
    preprocess_fold,
)


def center_kernel(K: np.ndarray) -> np.ndarray:
    """Center a Gram matrix in feature space: ``K_c = H K H``."""
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def centered_kta(K: np.ndarray, y: np.ndarray) -> float:
    """Compute Centered Kernel-Target Alignment in ``[-1, 1]``."""
    y_signed = np.where(np.asarray(y) == 1, 1.0, -1.0)
    K_target = np.outer(y_signed, y_signed)
    Kc = center_kernel(K)
    Tc = center_kernel(K_target)
    denom = float(np.linalg.norm(Kc, "fro") * np.linalg.norm(Tc, "fro")) + 1e-12
    return float(np.sum(Kc * Tc) / denom)


def score_kta(
    X_scaled: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, float, str]:
    """Compute RBF KTA, ZZ-Map KTA, lift, and verdict on already-scaled features."""
    n_features = X_scaled.shape[1]
    K_rbf = rbf_kernel(X_scaled, gamma=1.0 / n_features)
    kta_rbf = centered_kta(K_rbf, y)

    dev = get_device(n_qubits=n_features)
    compute_qkernel = build_kernel_fn(dev, n_qubits=n_features)
    K_quantum = compute_qkernel(X_scaled, X_scaled)
    kta_quantum = centered_kta(K_quantum, y)

    lift = kta_quantum - kta_rbf
    if lift > 0.05:
        verdict = "GO — Quantum ZZ-Map aligns measurably better than RBF."
    elif lift > 0.0:
        verdict = "BORDERLINE — Marginal quantum alignment lift; benchmark against classical models."
    else:
        verdict = "NO-GO — Classical RBF aligns better or equally; use classical ML."
    return kta_rbf, kta_quantum, lift, verdict


def load_data(
    dataset: str = "synthetic",
    csv_path: str | None = None,
    target_col: str | None = None,
    max_rows: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Load synthetic, breast_cancer, or CSV data. Returns ``(X, y, use_pca4)``."""
    if csv_path is not None:
        df = pd.read_csv(csv_path).dropna()
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=seed)
        target = target_col if target_col else df.columns[-1]
        y = df[target].astype(int).to_numpy()
        X_df = df.drop(columns=[target]).select_dtypes(include=[np.number])
        if X_df.shape[1] > 8:
            raise ValueError(
                f"Found {X_df.shape[1]} numeric features. Reduce to <= 8 features before quantum kernel qualification."
            )
        return X_df.to_numpy(dtype=float), y, False

    if dataset == "synthetic":
        X, y = generate_parity_data(n_samples=max_rows, n_features=4, seed=seed)
        return X, y, False
    if dataset == "breast_cancer":
        X, y = load_breast_cancer_4d(n_samples=max_rows, seed=seed)
        return X, y, True
    raise ValueError(f"Unsupported dataset: {dataset}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Centered KTA Qualification Tool")
    parser.add_argument("--dataset", choices=["synthetic", "breast_cancer"], default="synthetic")
    parser.add_argument("--csv", type=str, default=None, help="Path to binary classification CSV")
    parser.add_argument("--target", type=str, default=None, help="Binary target column name (0/1)")
    parser.add_argument("--max-rows", type=int, default=120, help="Subsample size for audit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X, y, use_pca4 = load_data(
        dataset=args.dataset,
        csv_path=args.csv,
        target_col=args.target,
        max_rows=args.max_rows,
        seed=args.seed,
    )
    if use_pca4:
        X_scaled, _ = preprocess_fold(X, X, use_pca4=True, seed=args.seed)
    else:
        X_scaled = MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2)).fit_transform(X)

    kta_rbf, kta_quantum, lift, verdict = score_kta(X_scaled, y)
    source_label = args.csv if args.csv else args.dataset
    print(f"\nCentered Kernel-Target Alignment (KTA) Audit [{source_label}]")
    print(f"Samples Audited       : {len(X)} rows x {X_scaled.shape[1]} features")
    print(f"Classical RBF KTA     : {kta_rbf:.4f}")
    print(f"Quantum ZZ-Map KTA    : {kta_quantum:.4f}")
    print(f"Alignment Lift (Q-RBF): {lift:+.4f}")
    print(f"VERDICT               : {verdict}")


if __name__ == "__main__":
    main()
