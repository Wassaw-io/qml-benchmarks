"""Budget-Constrained mRMR Feature Selection: D-Wave CQM vs. Exact Classical MILP.

Formulates Minimum Redundancy, Maximum Relevance (mRMR) feature selection as a
Constrained Quadratic Model (CQM) with:
  - Exact cardinality constraint: sum(x_i) == K
  - Optional hard monthly API budget constraint: sum(cost_i * x_i) <= B

Compares:
  1. Cost-blind Lasso (L1 Logistic Regression top-K)
  2. Cost-blind Greedy Forward Selection (SequentialFeatureSelector)
  3. Unconstrained mRMR (Exact MILP & CQM Local SA)
  4. Budget-constrained mRMR (CQM Local SA, or D-Wave Leap Hybrid with --cloud)
  5. Budget-constrained mRMR (Exact Classical MILP via scipy.optimize.milp / HiGHS)
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import dimod
import numpy as np
from dimod import Binary, ConstrainedQuadraticModel, quicksum
from dwave.samplers import SimulatedAnnealingSampler
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SequentialFeatureSelector, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def generate_churn_data(
    n_samples: int = 180,
    n_features: int = 60,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate wide, shallow synthetic churn data with acquisition costs ($100 units)."""
    rng = np.random.default_rng(seed)
    X_true = rng.standard_normal((n_samples, 5))
    logits = (
        1.15 * X_true[:, 0]
        - 1.05 * X_true[:, 1]
        + 0.95 * X_true[:, 2]
        - 0.90 * X_true[:, 3]
        + 0.85 * X_true[:, 4]
        + rng.normal(0.0, 0.55, size=n_samples)
    )
    y = (logits > 0.0).astype(int)

    n_redundant = min(15, max(0, n_features - 5))
    X_redundant = np.column_stack(
        [X_true[:, 0] + rng.normal(0.0, 0.25, size=n_samples) for _ in range(n_redundant)]
    )
    n_noise = max(0, n_features - 5 - n_redundant)
    X_noise = rng.standard_normal((n_samples, n_noise))

    X = np.hstack([X_true, X_redundant, X_noise])

    costs = np.zeros(n_features, dtype=int)
    costs[0], costs[1] = 4, 4  # $400/mo external APIs
    costs[2], costs[3] = 0, 0  # $0/mo internal CRM
    costs[4] = 1               # $100/mo billing webhook
    if n_redundant > 0:
        costs[5] = 0           # $0/mo free internal proxy for Driver 0
    if n_redundant > 1:
        costs[6 : 5 + n_redundant] = rng.choice([2, 3, 4], size=n_redundant - 1)
    if n_noise > 0:
        costs[5 + n_redundant :] = rng.choice([0, 1, 2, 3], size=n_noise)

    return X, y, costs


def load_breast_cancer_costed(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real Breast Cancer Wisconsin dataset (N=569, P=30) with synthetic cost tiers.

    Assigns higher synthetic acquisition costs (3-4 units) to the top-10
    univariate-MI features, moderate costs (1-2 units) to the middle 10,
    and zero cost to the remaining 10, to test budget-constrained mRMR on
    real correlated features.
    """
    data = load_breast_cancer()
    X, y = data.data, data.target
    mi = mutual_info_classif(StandardScaler().fit_transform(X), y, random_state=seed)
    order = np.argsort(mi)[::-1]

    rng = np.random.default_rng(seed)
    costs = np.zeros(X.shape[1], dtype=int)
    costs[order[:10]] = rng.choice([3, 4], size=10)
    costs[order[10:20]] = rng.choice([1, 2], size=10)
    costs[order[20:]] = 0
    return X, y, costs


def compute_mrmr_terms(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    relevance_metric: str = "f_stat",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized relevance (ANOVA F-stat or MI) and |Pearson| redundancy."""
    if relevance_metric == "f_stat":
        f_vals, _ = f_classif(X_train, y_train)
        relevance = np.nan_to_num(f_vals, nan=0.0)
    elif relevance_metric == "mi":
        relevance = mutual_info_classif(X_train, y_train, random_state=seed)
    else:
        raise ValueError(f"Unsupported relevance_metric: {relevance_metric}")
    relevance = relevance / (float(relevance.max()) + 1e-9)
    corr = np.abs(np.corrcoef(X_train, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 0.0)
    return relevance, corr


def evaluate_mrmr_objective(
    selected: list[int] | np.ndarray,
    relevance: np.ndarray,
    corr: np.ndarray,
    costs: np.ndarray,
    alpha: float = 0.85,
    gamma: float = 0.05,
    use_budget_tiebreak: bool = True,
) -> float:
    """Evaluate exact mRMR objective value for a selected index subset."""
    idx = sorted(int(i) for i in selected)
    eff_gamma = gamma if use_budget_tiebreak else 0.0
    lin = sum(-float(relevance[i]) + eff_gamma * float(costs[i]) for i in idx)
    quad = 0.0
    for pos_a in range(len(idx)):
        ia = idx[pos_a]
        for pos_b in range(pos_a + 1, len(idx)):
            ib = idx[pos_b]
            quad += alpha * float(corr[ia, ib])
    return float(lin + quad)


def build_feature_selection_cqm(
    relevance: np.ndarray,
    corr: np.ndarray,
    costs: np.ndarray,
    k_features: int = 5,
    budget_units: int | None = 5,
    alpha: float = 0.85,
    gamma: float = 0.05,
) -> ConstrainedQuadraticModel:
    """Construct an mRMR Constrained Quadratic Model (CQM)."""
    n_features = len(relevance)
    eff_gamma = gamma if budget_units is not None else 0.0

    cqm = ConstrainedQuadraticModel()
    x = [Binary(f"f_{i}") for i in range(n_features)]

    linear_terms = quicksum(
        (-float(relevance[i]) + eff_gamma * float(costs[i])) * x[i]
        for i in range(n_features)
    )
    quad_terms = quicksum(
        alpha * float(corr[i, j]) * x[i] * x[j]
        for i in range(n_features)
        for j in range(i + 1, n_features)
    )
    cqm.set_objective(linear_terms + quad_terms)

    cqm.add_constraint(quicksum(x) == k_features, label="exact_k_features")
    if budget_units is not None:
        cqm.add_constraint(
            quicksum(int(costs[i]) * x[i] for i in range(n_features)) <= budget_units,
            label="monthly_budget_cap",
        )
    return cqm


def solve_cqm(
    cqm: ConstrainedQuadraticModel,
    use_cloud: bool = False,
    num_reads: int = 200,
    lagrange_multiplier: float = 10.0,
    seed: int = 42,
) -> tuple[list[int], float, float]:
    """Solve CQM on D-Wave Leap Hybrid (--cloud) or local BQM Simulated Annealing."""
    t0 = time.perf_counter()
    if use_cloud:
        from dwave.system import LeapHybridCQMSampler

        sampler = LeapHybridCQMSampler()
        sampleset = sampler.sample_cqm(
            cqm, time_limit=5, label="Budget-mRMR-Feature-Selection"
        )
        feasible = sampleset.filter(lambda d: d.is_feasible)
        if len(feasible) == 0:
            raise RuntimeError("No feasible solution returned by LeapHybridCQMSampler.")
        best_sample = feasible.first.sample
        best_energy = float(cqm.objective.energy(best_sample))
    else:
        sampler = SimulatedAnnealingSampler()
        best_sample: dict[str, int] | None = None
        best_energy = np.inf

        for mult, reads in ((lagrange_multiplier, num_reads), (25.0, max(400, num_reads * 2))):
            bqm, invert = dimod.cqm_to_bqm(cqm, lagrange_multiplier=mult)
            bqm_sampleset = sampler.sample(bqm, num_reads=reads, seed=seed)
            for sample in bqm_sampleset.samples():
                cqm_sample = invert(sample)
                if cqm.check_feasible(cqm_sample):
                    energy = float(cqm.objective.energy(cqm_sample))
                    if energy < best_energy:
                        best_energy = energy
                        best_sample = dict(cqm_sample)
            if best_sample is not None:
                break

        if best_sample is None:
            raise RuntimeError("Local SA did not find a feasible solution. Increase num_reads.")

    elapsed = time.perf_counter() - t0
    selected = sorted(int(k.split("_")[1]) for k, v in best_sample.items() if v == 1)
    return selected, float(best_energy), float(elapsed)


def solve_mrmr_milp(
    relevance: np.ndarray,
    corr: np.ndarray,
    costs: np.ndarray,
    k_features: int = 5,
    budget_units: int | None = 5,
    alpha: float = 0.85,
    gamma: float = 0.05,
) -> tuple[list[int], float, float]:
    """Exact classical MILP baseline (scipy.optimize.milp / HiGHS) via Fortet linearization.

    Linearizes ``z_ij = x_i * x_j`` for pairs with ``alpha * corr[i, j] > 0`` using
    ``z_ij >= 0`` and ``x_i + x_j - z_ij <= 1``.
    """
    t0 = time.perf_counter()
    n_features = len(relevance)
    eff_gamma = gamma if budget_units is not None else 0.0

    pairs = [
        (i, j, alpha * float(corr[i, j]))
        for i in range(n_features)
        for j in range(i + 1, n_features)
        if alpha * float(corr[i, j]) > 0.0
    ]
    n_pairs = len(pairs)
    n_vars = n_features + n_pairs

    c = np.zeros(n_vars, dtype=float)
    for i in range(n_features):
        c[i] = -float(relevance[i]) + eff_gamma * float(costs[i])
    for p_idx, (_, _, w_ij) in enumerate(pairs):
        c[n_features + p_idx] = w_ij

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:n_features] = 1  # x_i binary; z_ij continuous in [0, 1]

    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lbs: list[float] = []
    ubs: list[float] = []

    # Row 0: sum(x_i) == k_features
    row_idx = 0
    for i in range(n_features):
        rows.append(row_idx)
        cols.append(i)
        vals.append(1.0)
    lbs.append(float(k_features))
    ubs.append(float(k_features))
    row_idx += 1

    # Row 1 (optional): sum(cost_i * x_i) <= budget_units
    if budget_units is not None:
        for i in range(n_features):
            if costs[i] != 0:
                rows.append(row_idx)
                cols.append(i)
                vals.append(float(costs[i]))
        lbs.append(-np.inf)
        ubs.append(float(budget_units))
        row_idx += 1

    # Linearization rows: x_i + x_j - z_ij <= 1
    for p_idx, (i, j, _) in enumerate(pairs):
        rows.extend([row_idx, row_idx, row_idx])
        cols.extend([i, j, n_features + p_idx])
        vals.extend([1.0, 1.0, -1.0])
        lbs.append(-np.inf)
        ubs.append(1.0)
        row_idx += 1

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, n_vars))
    constraints = LinearConstraint(A, lb=np.array(lbs), ub=np.array(ubs))

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
    if not res.success:
        raise RuntimeError(f"MILP solver failed: {res.message}")

    elapsed = time.perf_counter() - t0
    selected = [i for i in range(n_features) if res.x[i] > 0.5]
    return selected, float(res.fun), float(elapsed)


def evaluate_single_seed(
    dataset: str = "synthetic",
    n_samples: int = 180,
    n_features: int = 60,
    k_features: int = 5,
    budget_units: int = 5,
    seed: int = 42,
    use_cloud: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run all selectors on a single train/test split and return metrics."""
    if dataset == "synthetic":
        X, y, costs = generate_churn_data(n_samples=n_samples, n_features=n_features, seed=seed)
    elif dataset == "breast_cancer":
        X, y, costs = load_breast_cancer_costed(seed=seed)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    relevance, corr = compute_mrmr_terms(X_train_s, y_train, seed=seed)

    # 1. Cost-blind Lasso (L1)
    lasso = LogisticRegression(l1_ratio=1.0, solver="newton-cd", alpha=4.0, random_state=seed)
    lasso.fit(X_train_s, y_train)
    lasso_idx = np.argsort(np.abs(lasso.coef_[0]))[-k_features:].tolist()

    # 2. Cost-blind Greedy Forward Selection
    sfs = SequentialFeatureSelector(
        LogisticRegression(max_iter=500, random_state=seed),
        n_features_to_select=k_features,
        direction="forward",
        cv=3,
    )
    sfs.fit(X_train_s, y_train)
    greedy_idx = np.where(sfs.get_support())[0].tolist()

    # 3. Unconstrained mRMR (Exact MILP)
    unconstrained_milp_idx, unconstrained_milp_e, unconstrained_milp_t = solve_mrmr_milp(
        relevance, corr, costs, k_features=k_features, budget_units=None
    )

    # 4. Budget-Constrained mRMR (CQM Local SA or Leap Cloud)
    cqm_budget = build_feature_selection_cqm(
        relevance, corr, costs, k_features=k_features, budget_units=budget_units
    )
    cqm_idx, cqm_e, cqm_t = solve_cqm(cqm_budget, use_cloud=use_cloud, seed=seed)

    # 5. Budget-Constrained mRMR (Exact Classical MILP)
    milp_idx, milp_e, milp_t = solve_mrmr_milp(
        relevance, corr, costs, k_features=k_features, budget_units=budget_units
    )

    selections: dict[str, tuple[list[int], float | None, float | None]] = {
        "Lasso (L1 Top-K)": (lasso_idx, None, None),
        "Greedy Forward (Top-K)": (greedy_idx, None, None),
        "mRMR Unconstrained (MILP)": (unconstrained_milp_idx, unconstrained_milp_e, unconstrained_milp_t),
        f"mRMR Budget CQM ({'Cloud' if use_cloud else 'Local SA'})": (cqm_idx, cqm_e, cqm_t),
        "mRMR Budget Exact (MILP)": (milp_idx, milp_e, milp_t),
    }

    results: dict[str, dict[str, Any]] = {}
    for name, (idx, energy, elapsed) in selections.items():
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(X_train_s[:, idx], y_train)
        probs = clf.predict_proba(X_test_s[:, idx])[:, 1]
        auc = float(roc_auc_score(y_test, probs))
        cost_units = int(costs[idx].sum())
        monthly_cost = cost_units * 100
        lift_per_100 = (auc - 0.50) / max(cost_units, 1)
        results[name] = {
            "auc": auc,
            "monthly_cost": monthly_cost,
            "cost_units": cost_units,
            "lift_per_100": float(lift_per_100),
            "compliant": monthly_cost <= budget_units * 100,
            "energy": energy,
            "elapsed_sec": elapsed,
            "selected": sorted(idx),
        }
    return results


def run_multiseed_benchmark(
    dataset: str = "synthetic",
    n_samples: int = 180,
    n_features: int = 60,
    k_features: int = 5,
    budget_units: int = 5,
    n_seeds: int = 10,
    base_seed: int = 42,
    use_cloud: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run multi-seed evaluation and aggregate mean/std metrics."""
    per_seed = [
        evaluate_single_seed(
            dataset=dataset,
            n_samples=n_samples,
            n_features=n_features,
            k_features=k_features,
            budget_units=budget_units,
            seed=base_seed + offset,
            use_cloud=use_cloud,
        )
        for offset in range(n_seeds)
    ]

    method_names = list(per_seed[0].keys())
    summary: dict[str, dict[str, Any]] = {}
    for name in method_names:
        aucs = [r[name]["auc"] for r in per_seed]
        costs = [r[name]["monthly_cost"] for r in per_seed]
        lifts = [r[name]["lift_per_100"] for r in per_seed]
        comps = [1.0 if r[name]["compliant"] else 0.0 for r in per_seed]
        energies = [r[name]["energy"] for r in per_seed if r[name]["energy"] is not None]
        times = [r[name]["elapsed_sec"] for r in per_seed if r[name]["elapsed_sec"] is not None]

        summary[name] = {
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs, ddof=1)) if n_seeds > 1 else 0.0,
            "cost_mean": float(np.mean(costs)),
            "cost_std": float(np.std(costs, ddof=1)) if n_seeds > 1 else 0.0,
            "lift_per_100_mean": float(np.mean(lifts)),
            "compliance_rate": float(np.mean(comps)),
            "energy_mean": float(np.mean(energies)) if energies else None,
            "elapsed_mean_sec": float(np.mean(times)) if times else None,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Budget-Constrained mRMR CQM vs. MILP Benchmark")
    parser.add_argument("--dataset", choices=["synthetic", "breast_cancer"], default="synthetic")
    parser.add_argument("--n-samples", type=int, default=180)
    parser.add_argument("--n-features", type=int, default=60)
    parser.add_argument("--k-features", type=int, default=5)
    parser.add_argument("--budget-units", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--cloud", action="store_true", help="Run CQM on D-Wave LeapHybridCQMSampler")
    args = parser.parse_args()

    summary = run_multiseed_benchmark(
        dataset=args.dataset,
        n_samples=args.n_samples,
        n_features=args.n_features,
        k_features=args.k_features,
        budget_units=args.budget_units,
        n_seeds=args.seeds,
        use_cloud=args.cloud,
    )

    print(
        f"\nCase Study 2 ({args.dataset}, K={args.k_features}, Cap=${args.budget_units * 100}/mo, {args.seeds} seeds)"
    )
    print(
        f"{'Method':<30} | {'ROC-AUC':<15} | {'Cost/Mo':<15} | {'Lift/$100':<10} | {'Compliant':<9} | {'Time(ms)'}"
    )
    print("-" * 100)
    for name, m in summary.items():
        auc_s = f"{m['auc_mean']:.3f} +/- {m['auc_std']:.3f}"
        cost_s = f"${m['cost_mean']:.0f} +/- {m['cost_std']:.0f}"
        comp_s = f"{m['compliance_rate'] * 100:.0f}%"
        time_s = f"{m['elapsed_mean_sec'] * 1000:.1f}" if m["elapsed_mean_sec"] is not None else "-"
        print(
            f"{name:<30} | {auc_s:<15} | {cost_s:<15} | {m['lift_per_100_mean']:<10.3f} | {comp_s:<9} | {time_s}"
        )


if __name__ == "__main__":
    main()
