# QR-Preconditioned Least Squares versus ADMM-LASSO for Sparse Regression

## 1. Project Overview

This project studies numerical methods for high-dimensional sparse linear regression.

It implements and compares:
- Ordinary LSQR
- QR-preconditioned LSQR
- ADMM-LASSO
- CAASR (Condition-Aware Adaptive Sparse Regression)

CAASR is an adaptive solver-selection workflow that evaluates eligible candidates using training and validation data, applies a sparsity-aware selection rule, and refits the selected method without using test data.

## 2. Mathematical Problem

The sparse regression model is:

\[
b=Ax^*+\epsilon
\]

where \(A\) is the design matrix, \(x^*\) is the sparse ground-truth coefficient vector, and \(\epsilon\) is Gaussian noise.

The objective is to estimate the unknown coefficient vector while balancing prediction accuracy, sparsity, and computational cost.

## 3. Implemented Methods

### Ordinary LSQR
Solves the least-squares problem:

\[
\min_x \frac{1}{2}\|Ax-b\|_2^2
\]

### QR-Preconditioned LSQR
Uses a randomized sketch and QR factorization to construct a preconditioner. It is considered when the training matrix has at least as many rows as columns and has full column rank.

### ADMM-LASSO
Solves:

\[
\min_x \frac{1}{2}\|Ax-b\|_2^2+\lambda\|x\|_1
\]

ADMM uses variable splitting and soft-thresholding to incorporate sparsity regularization.

### CAASR
The adaptive workflow:
1. Evaluates ordinary LSQR.
2. Checks whether QR-preconditioned LSQR is applicable.
3. Filters QR candidates using condition-number improvement.
4. Generates ADMM-LASSO candidates using a data-scaled regularization grid.
5. Evaluates candidates on validation data.
6. Applies a validation threshold and sparsity-aware tie-breaking.
7. Refits the selected method using training and validation data.
8. Evaluates the final model on held-out test data.

CAASR is an experimental heuristic. Its theoretical optimality and superiority over existing methods have not been established.

## 4. Repository Structure

```text
QR_ADMM_Capstone/
├── src/
│   ├── data_generator.py
│   ├── lsqr_solver.py
│   ├── qr_preconditioner.py
│   ├── admm_lasso.py
│   ├── evaluation.py
│   ├── experiment_runner.py
│   ├── visualize_dataset.py
│   └── plot_results.py
├── docs/
│   ├── mathematical_model.md
│   ├── adaptive_algorithm.md
│   └── experimental_results.md
├── experiments/
│   └── results/
│       ├── baseline_repeated_trials.csv
│       ├── baseline_repeated_summary.csv
│       └── plots/
└── README.md
