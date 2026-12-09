"""Quantum Kernel SVM (ZZ-Feature Map) vs. Classical Baselines.

Compares a 2-layer entangling ZZ-Feature Map quantum kernel (PennyLane
``default.qubit`` locally, or AWS Braket SV1/QPU with ``--cloud``) against
Logistic Regression, Classical RBF SVM (default and CV-tuned), and Random Forest.

Synthetic benchmark:
    4-way multiplicative parity signal ``prod_k sin(2 * x_k)`` on
    ``[-pi/2, pi/2]^4`` where single-feature marginals carry zero correlation
    with the label.

Real-data negative control (``--dataset breast_cancer``):
    UCI / scikit-learn Breast Cancer Wisconsin (569 samples, 30 features)
    reduced to 4 PCA components fit strictly inside each training fold.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pennylane as qml
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

DEFAULT_BRAKET_ARN = "arn:aws:braket:::device/quantum-simulator/amazon/sv1"


def _zz_separating_observable(n_qubits: int, obs_seed: int = 123) -> np.ndarray:
    """Fixed Hermitian observable ``M = V^dag Z^{\\otimes n} V`` (Havlicek et al. 2019)."""
    rng_v = np.random.default_rng(obs_seed)
    dim = 2**n_qubits
    A = rng_v.normal(size=(dim, dim)) + 1j * rng_v.normal(size=(dim, dim))
    V, _ = np.linalg.qr(A)
    z_parity = np.diag(
        [1.0 if bin(k).count("1") % 2 == 0 else -1.0 for k in range(dim)]
    )
    return V.conj().T @ z_parity @ V


def generate_zz_separable_data(
    n_samples: int = 120,
    n_features: int = 4,
    margin: float = 0.25,
    noise_std: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Havlicek-style synthetic data separable in the 2-layer ZZ Hilbert space."""
    rng = np.random.default_rng(seed)
    dev = qml.device("default.qubit", wires=n_features)

    @qml.qnode(dev)
    def state_qnode(x: np.ndarray):
        zz_feature_map(x, n_qubits=n_features, layers=2)
        return qml.state()

    M = _zz_separating_observable(n_features, obs_seed=123)
    X_parts: list[np.ndarray] = []
    scores_parts: list[np.ndarray] = []
    collected = 0
    while collected < n_samples:
        batch = max(n_samples * 6, 1000)
        X_cand = rng.uniform(-np.pi / 2, np.pi / 2, size=(batch, n_features))
        S_cand = np.asarray(state_qnode(X_cand), dtype=complex)
        scores = np.real(np.einsum("ij,jk,ik->i", S_cand.conj(), M, S_cand))
        keep = np.abs(scores) >= margin
        if np.any(keep):
            X_parts.append(X_cand[keep])
            scores_parts.append(scores[keep])
            collected += int(np.sum(keep))

    X = np.vstack(X_parts)[:n_samples]
    s = np.concatenate(scores_parts)[:n_samples]
    if noise_std > 0.0:
        s = s + rng.normal(0.0, noise_std, size=n_samples)
    y = (s > 0.0).astype(int)
    return X, y


generate_parity_data = generate_zz_separable_data


def load_breast_cancer_4d(
    n_samples: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Load Breast Cancer dataset and stratified-subsample to ``n_samples``.

    Returns raw 30-dimensional features; PCA-4 and scaling are fit strictly
    inside each training fold to prevent data leakage.
    """
    data = load_breast_cancer()
    X, y = data.data, data.target
    if n_samples < len(y):
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=seed)
        idx, _ = next(splitter.split(X, y))
        X, y = X[idx], y[idx]
    return X, y


def get_device(
    n_qubits: int,
    use_cloud: bool = False,
    device_arn: str = DEFAULT_BRAKET_ARN,
    shots: int | None = None,
):
    """Return a local PennyLane ``default.qubit`` or AWS Braket remote device."""
    if use_cloud:
        return qml.device(
            "braket.aws.qubit",
            device_arn=device_arn,
            wires=n_qubits,
            shots=shots,
            parallel=True,
        )
    return qml.device("default.qubit", wires=n_qubits, shots=shots)


def zz_feature_map(x: np.ndarray, n_qubits: int, layers: int = 2) -> None:
    """2-layer entangling ZZ-Feature Map encoding pairwise feature products."""
    for _ in range(layers):
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
            qml.RZ(2.0 * x[..., i], wires=i)
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                qml.CNOT(wires=[i, j])
                qml.RZ(2.0 * x[..., i] * x[..., j], wires=j)
                qml.CNOT(wires=[i, j])


def build_overlap_kernel_fn(dev, n_qubits: int, layers: int = 2):
    """Build an overlap-circuit kernel function ``K(A, B)`` for shot/cloud execution."""

    @qml.qnode(dev)
    def kernel_circuit(x1: np.ndarray, x2: np.ndarray):
        zz_feature_map(x1, n_qubits=n_qubits, layers=layers)
        qml.adjoint(zz_feature_map)(x2, n_qubits=n_qubits, layers=layers)
        return qml.probs(wires=range(n_qubits))

    def kernel_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        K = np.zeros((len(A), len(B)), dtype=float)
        symmetric = A is B
        for i, a in enumerate(A):
            start_j = i if symmetric else 0
            for j in range(start_j, len(B)):
                val = float(kernel_circuit(a, B[j])[0])
                K[i, j] = val
                if symmetric and i != j:
                    K[j, i] = val
        return K

    return kernel_matrix


def build_statevector_kernel_fn(dev, n_qubits: int, layers: int = 2):
    """Build an exact statevector kernel function ``K(A, B) = |<phi(a)|phi(b)>|^2``.

    Requires an analytic statevector simulator (``default.qubit`` with ``shots=None``).
    Evaluates ``O(|A| + |B|)`` circuits instead of ``O(|A| * |B|)``.
    """

    @qml.qnode(dev)
    def state_circuit(x: np.ndarray):
        zz_feature_map(x, n_qubits=n_qubits, layers=layers)
        return qml.state()

    def kernel_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        states_A = np.asarray(state_circuit(np.asarray(A, dtype=float)), dtype=complex)
        if A is B:
            states_B = states_A
        else:
            states_B = np.asarray(state_circuit(np.asarray(B, dtype=float)), dtype=complex)
        overlaps = states_A @ states_B.conj().T
        return np.real(overlaps * overlaps.conj())

    return kernel_matrix


def build_kernel_fn(
    dev,
    n_qubits: int,
    layers: int = 2,
    use_cloud: bool = False,
    shots: int | None = None,
):
    """Select exact statevector kernel locally (shots=None) or overlap circuit otherwise."""
    if not use_cloud and shots is None:
        return build_statevector_kernel_fn(dev, n_qubits=n_qubits, layers=layers)
    return build_overlap_kernel_fn(dev, n_qubits=n_qubits, layers=layers)


def preprocess_fold(
    X_train: np.ndarray,
    X_test: np.ndarray,
    use_pca4: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit preprocessing strictly on ``X_train`` and transform ``X_train, X_test``."""
    X_tr, X_te = X_train, X_test
    if use_pca4:
        std = StandardScaler()
        X_tr = std.fit_transform(X_tr)
        X_te = std.transform(X_te)
        pca = PCA(n_components=4, random_state=seed)
        X_tr = pca.fit_transform(X_tr)
        X_te = pca.transform(X_te)

    scaler = MinMaxScaler(feature_range=(-np.pi / 2, np.pi / 2))
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    return X_tr_s, X_te_s


def evaluate_split(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    use_pca4: bool = False,
    seed: int = 42,
    use_cloud: bool = False,
    device_arn: str = DEFAULT_BRAKET_ARN,
    shots: int | None = None,
    layers: int = 2,
) -> dict[str, dict[str, float]]:
    """Evaluate all classical baselines and Quantum SVM on a single train/test split."""
    X_tr_s, X_te_s = preprocess_fold(X_train, X_test, use_pca4=use_pca4, seed=seed)
    n_qubits = X_tr_s.shape[1]

    cv_folds = min(3, int(np.bincount(y_train).min()))
    rbf_cv = GridSearchCV(
        SVC(kernel="rbf", random_state=seed),
        param_grid={"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.1, 0.5, 1.0, 2.0]},
        cv=max(2, cv_folds),
        n_jobs=1,
    )

    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Classical SVM (RBF)": SVC(kernel="rbf", C=1.0, random_state=seed),
        "Classical SVM (RBF, CV)": rbf_cv,
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=seed),
    }

    results: dict[str, dict[str, float]] = {}
    for name, clf in models.items():
        clf.fit(X_tr_s, y_train)
        preds = clf.predict(X_te_s)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
        }

    dev = get_device(n_qubits, use_cloud=use_cloud, device_arn=device_arn, shots=shots)
    compute_kernel = build_kernel_fn(
        dev, n_qubits=n_qubits, layers=layers, use_cloud=use_cloud, shots=shots
    )
    K_train = compute_kernel(X_tr_s, X_tr_s)
    K_test = compute_kernel(X_te_s, X_tr_s)

    qsvm = GridSearchCV(
        SVC(kernel="precomputed", random_state=seed),
        param_grid={"C": [1.0, 10.0]},
        cv=max(2, cv_folds),
        n_jobs=1,
    )
    qsvm.fit(K_train, y_train)
    q_preds = qsvm.predict(K_test)
    q_label = "Quantum SVM (AWS Braket)" if use_cloud else "Quantum SVM (ZZ-Map)"
    results[q_label] = {
        "accuracy": float(accuracy_score(y_test, q_preds)),
        "f1": float(f1_score(y_test, q_preds, zero_division=0)),
    }
    return results


def run_multiseed_benchmark(
    dataset: str = "synthetic",
    n_samples: int = 120,
    n_seeds: int = 10,
    base_seed: int = 42,
    noise_std: float = 0.0,
    test_size: float = 0.25,
    use_cloud: bool = False,
    device_arn: str = DEFAULT_BRAKET_ARN,
    shots: int | None = None,
) -> dict[str, dict[str, float]]:
    """Run multi-seed evaluation and aggregate mean/std Accuracy and F1 per model."""
    per_seed: list[dict[str, dict[str, float]]] = []
    use_pca4 = dataset == "breast_cancer"

    for offset in range(n_seeds):
        seed = base_seed + offset
        if dataset == "synthetic":
            X, y = generate_zz_separable_data(
                n_samples=n_samples, n_features=4, noise_std=noise_std, seed=seed
            )
        elif dataset == "breast_cancer":
            X, y = load_breast_cancer_4d(n_samples=n_samples, seed=seed)
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
        split_res = evaluate_split(
            X_train,
            X_test,
            y_train,
            y_test,
            use_pca4=use_pca4,
            seed=seed,
            use_cloud=use_cloud,
            device_arn=device_arn,
            shots=shots,
        )
        per_seed.append(split_res)

    model_names = list(per_seed[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for name in model_names:
        accs = [r[name]["accuracy"] for r in per_seed]
        f1s = [r[name]["f1"] for r in per_seed]
        summary[name] = {
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)) if n_seeds > 1 else 0.0,
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)) if n_seeds > 1 else 0.0,
        }
    return summary


def run_crossover_curve(
    sample_sizes: list[int] | None = None,
    n_seeds: int = 10,
    base_seed: int = 42,
    noise_std: float = 0.0,
) -> dict[int, dict[str, dict[str, float]]]:
    """Run synthetic multi-seed benchmark across sample sizes ``N``."""
    if sample_sizes is None:
        sample_sizes = [60, 120, 200, 320, 500]
    curve: dict[int, dict[str, dict[str, float]]] = {}
    for n in sample_sizes:
        curve[n] = run_multiseed_benchmark(
            dataset="synthetic",
            n_samples=n,
            n_seeds=n_seeds,
            base_seed=base_seed,
            noise_std=noise_std,
        )
    return curve


def _print_summary(title: str, summary: dict[str, dict[str, float]]) -> None:
    print(f"\n{title}")
    print(f"{'Model':<26} | {'Accuracy (mean +/- std)':<24} | {'F1 (mean +/- std)':<22}")
    print("-" * 78)
    for name, m in summary.items():
        acc_str = f"{m['acc_mean']:.3f} +/- {m['acc_std']:.3f}"
        f1_str = f"{m['f1_mean']:.3f} +/- {m['f1_std']:.3f}"
        print(f"{name:<26} | {acc_str:<24} | {f1_str:<22}")


def main() -> None:
    parser = argparse.ArgumentParser(description="qSVM ZZ-Feature Map Benchmark")
    parser.add_argument("--dataset", choices=["synthetic", "breast_cancer"], default="synthetic")
    parser.add_argument("--n-samples", type=int, default=120)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--crossover", action="store_true", help="Run N-crossover curve on synthetic data")
    parser.add_argument("--cloud", action="store_true", help="Run quantum kernel on AWS Braket")
    parser.add_argument("--device-arn", type=str, default=DEFAULT_BRAKET_ARN)
    parser.add_argument("--shots", type=int, default=None)
    args = parser.parse_args()

    summary = run_multiseed_benchmark(
        dataset=args.dataset,
        n_samples=args.n_samples,
        n_seeds=args.seeds,
        use_cloud=args.cloud,
        device_arn=args.device_arn,
        shots=args.shots,
    )
    _print_summary(
        f"Case Study 1 ({args.dataset}, N={args.n_samples}, {args.seeds} seeds)",
        summary,
    )

    if args.crossover:
        curve = run_crossover_curve(n_seeds=args.seeds)
        print("\nSynthetic Sample-Size (N) Crossover Curve (Accuracy mean +/- std)")
        print("-" * 78)
        for n, res in curve.items():
            row = " | ".join(
                f"{k}: {v['acc_mean']:.3f}" for k, v in res.items()
            )
            print(f"N={n:<4} | {row}")


if __name__ == "__main__":
    main()
