# Quantum & Quantum-Inspired ML Benchmarks (`qml-benchmarks`)

Reproducible multi-seed benchmarks isolating two narrow regimes where quantum or quantum-inspired formulations behave differently from standard classical baselines—paired with real-data negative controls, pre-screening diagnostics, and exact classical optimization baselines.

> **Honesty & Scope Note:** Both primary benchmarks use **synthetic data** constructed to isolate specific mathematical properties (Hilbert-space kernel alignment and constrained quadratic feature selection). They do **not** demonstrate universal quantum speedup, nor should synthetic numbers be extrapolated to real-world fraud or churn datasets. Each case study also includes a check on the public scikit-learn Breast Cancer Wisconsin dataset.

---

## Quickstart (Runs Locally, No Cloud Account Required)

```powershell
git clone https://github.com/Wassaw-io/qml-benchmarks.git
cd qml-benchmarks
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run unit tests
pytest -v

# Case Study 1: ZZ-Feature-Map qSVM & KTA Pre-Screen
python 01_quantum_kernel_fraud/kta_qualifier.py --dataset synthetic
python 01_quantum_kernel_fraud/kta_qualifier.py --dataset breast_cancer
python 01_quantum_kernel_fraud/qsvm_fraud_benchmark.py --dataset synthetic --crossover --seeds 10

# Case Study 2: Budget-Constrained mRMR (CQM Local SA vs. Exact MILP)
python 02_cqm_budget_feature_selection/cqm_budget_feature_selection.py --dataset synthetic --seeds 10
python 02_cqm_budget_feature_selection/cqm_budget_feature_selection.py --dataset breast_cancer --seeds 10

# Regenerate figures and results/benchmark_results.json
python scripts/generate_figures.py

# Optional interactive explorer
streamlit run app.py
```

### Optional Cloud Backends
- **Case Study 1 (AWS Braket):** Install `amazon-braket-pennylane-plugin>=1.28`, configure AWS credentials, and pass `--cloud` (defaults to SV1 managed simulator; override with `--device-arn` and `--shots`).
- **Case Study 2 (D-Wave Leap):** Set `DWAVE_API_TOKEN` and pass `--cloud` to route the `dimod.ConstrainedQuadraticModel` to `LeapHybridCQMSampler`.

---

## Case Study 1: ZZ-Feature-Map qSVM & KTA Pre-Screening

- **Code:** [`01_quantum_kernel_fraud/qsvm_fraud_benchmark.py`](01_quantum_kernel_fraud/qsvm_fraud_benchmark.py), [`01_quantum_kernel_fraud/kta_qualifier.py`](01_quantum_kernel_fraud/kta_qualifier.py)
- **Synthetic regime:** Havlicek-style concept in $[- \pi/2, \pi/2]^4$ labeled by $\operatorname{sign}(\langle \phi(x) | V^\dagger Z^{\otimes 4} V | \phi(x) \rangle)$ with margin $0.25$, where $|\phi(x)\rangle$ is a 2-layer entangling ZZ-Feature Map.
- **Real-data negative control:** scikit-learn Breast Cancer Wisconsin ($N=120$ stratified subsample, PCA-4 + scaling fit strictly inside each training fold).

| Dataset ($N=120$, 10 seeds) | LogReg Acc | RBF SVM (CV) Acc | Random Forest Acc | ZZ-Map qSVM Acc | Centered KTA (RBF → ZZ) |
| --- | --- | --- | --- | --- | --- |
| **Synthetic ZZ-Separable** | 0.687 ± 0.048 | 0.710 ± 0.072 | 0.680 ± 0.071 | **0.910 ± 0.035** | 0.045 → **0.189** (+0.144, `GO`) |
| **Breast Cancer (PCA-4)** | 0.943 ± 0.039 | **0.940 ± 0.041** (default: 0.950) | 0.923 ± 0.032 | 0.813 ± 0.063 | **0.588** → 0.203 (-0.385, `NO-GO`) |

![Case Study 1: Sample-size crossover and N=120 negative control](figures/qsvm_crossover.png)

---

## Case Study 2: Budget-Constrained mRMR Feature Selection (CQM vs. Exact MILP)

- **Code:** [`02_cqm_budget_feature_selection/cqm_budget_feature_selection.py`](02_cqm_budget_feature_selection/cqm_budget_feature_selection.py)
- **Problem:** Select $K=5$ features from $P=60$ multicollinear synthetic features ($N=180$, 10 seeds) under a hard $\$500/\text{mo}$ acquisition cap, using normalized ANOVA F-statistic relevance and $|\text{Pearson}|$ redundancy (`mRMR-F`).
- **Exact classical baseline:** `scipy.optimize.milp` (HiGHS) via Fortet linearization ($z_{ij} \ge x_i + x_j - 1$) separates the value of the *constrained mRMR formulation* from the *solver*.

| Method (Synthetic Churn, $P=60, K=5$, 10 seeds) | ROC-AUC | Monthly Cost | AUC Lift / \$100 | Budget Compliant ($\le\$500$) | Solver Time (ms) |
| --- | --- | --- | --- | --- | --- |
| **Lasso ($L_1$ Top-5)** | 0.980 ± 0.016 | \$780 ± 132 | 0.064 | 10% | — |
| **Greedy Forward (Top-5)** | 0.953 ± 0.057 | \$950 ± 259 | 0.051 | 0% | — |
| **mRMR Unconstrained (MILP)** | 0.963 ± 0.027 | \$870 ± 170 | 0.056 | 10% | 596 |
| **mRMR Budget CQM (Local SA)** | 0.873 ± 0.058 | **\$390 ± 137** | 0.119 | **100%** | 695 |
| **mRMR Budget Exact (MILP)** | **0.961 ± 0.037** | **\$420 ± 132** | **0.136** | **100%** | 547 |

On the real Breast Cancer Wisconsin dataset ($N=569, P=30, K=5$, 10 seeds) paired with synthetic cost tiers (3–4 units on top-10 MI features, 1–2 on middle-10, 0 on bottom-10), both Budget CQM (Local SA: `0.986` AUC at `\$450`, 100% compliant) and Budget Exact MILP (`0.985` AUC at `\$460`, 100% compliant) match unconstrained Lasso (`0.989` AUC at `\$1,210`, 0% compliant) while staying under the `\$500` cap.

![Case Study 2: ROC-AUC vs Monthly Data Spend Pareto](figures/cqm_budget_pareto.png)
