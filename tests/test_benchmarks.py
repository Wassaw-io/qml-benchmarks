"""Unit tests for Case Study 1 (ZZ-qSVM & KTA) and Case Study 2 (CQM & MILP)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pennylane as qml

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


def test_statevector_equals_overlap_kernel():
    rng = np.random.default_rng(7)
    X_a = rng.uniform(-np.pi / 2, np.pi / 2, size=(6, 4))
    X_b = rng.uniform(-np.pi / 2, np.pi / 2, size=(5, 4))

    dev = qml.device("default.qubit", wires=4)
    sv_fn = qsvm_mod.build_statevector_kernel_fn(dev, n_qubits=4, layers=2)
    ov_fn = qsvm_mod.build_overlap_kernel_fn(dev, n_qubits=4, layers=2)

    K_sv = sv_fn(X_a, X_b)
    K_ov = ov_fn(X_a, X_b)
    assert K_sv.shape == (6, 5)
    assert np.allclose(K_sv, K_ov, atol=1e-12)

    K_sym = sv_fn(X_a, X_a)
    assert np.allclose(np.diag(K_sym), 1.0, atol=1e-12)


def test_centered_kta_bounds_and_self_alignment():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    y_signed = np.where(y == 1, 1.0, -1.0)
    K_ideal = np.outer(y_signed, y_signed)
    assert np.isclose(kta_mod.centered_kta(K_ideal, y), 1.0, atol=1e-9)

    K_anti = -K_ideal
    assert np.isclose(kta_mod.centered_kta(K_anti, y), -1.0, atol=1e-9)

    rng = np.random.default_rng(11)
    Z = rng.normal(size=(12, 4))
    K_rand = Z @ Z.T
    val = kta_mod.centered_kta(K_rand, np.array([0, 1] * 6))
    assert -1.0 - 1e-9 <= val <= 1.0 + 1e-9


def test_cqm_and_milp_constraints_and_optimality():
    X, y, costs = cqm_mod.generate_churn_data(n_samples=120, n_features=30, seed=42)
    relevance, corr = cqm_mod.compute_mrmr_terms(X, y, seed=42)

    k_features = 5
    budget_units = 5

    cqm = cqm_mod.build_feature_selection_cqm(
        relevance, corr, costs, k_features=k_features, budget_units=budget_units
    )
    cqm_idx, cqm_energy, _ = cqm_mod.solve_cqm(cqm, use_cloud=False, num_reads=200, seed=42)
    milp_idx, milp_energy, _ = cqm_mod.solve_mrmr_milp(
        relevance, corr, costs, k_features=k_features, budget_units=budget_units
    )

    assert len(cqm_idx) == k_features
    assert len(milp_idx) == k_features
    assert int(costs[cqm_idx].sum()) <= budget_units
    assert int(costs[milp_idx].sum()) <= budget_units

    # MILP is exact global optimum, so its objective must be <= SA's objective
    assert milp_energy <= cqm_energy + 1e-6

    # Check evaluate_mrmr_objective matches MILP objective
    recomputed = cqm_mod.evaluate_mrmr_objective(
        milp_idx, relevance, corr, costs, alpha=0.85, gamma=0.05, use_budget_tiebreak=True
    )
    assert np.isclose(recomputed, milp_energy, atol=1e-6)
