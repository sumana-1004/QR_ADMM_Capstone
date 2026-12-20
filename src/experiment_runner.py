
"""Repeated experimental pipeline for the QR-ADMM Capstone."""

import csv
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
from sklearn.model_selection import train_test_split

from src.data_generator import generate_sparse_data
from src.lsqr_solver import solve_lsqr
from src.qr_preconditioner import qr_preconditioned_lsqr
from src.admm_lasso import admm_lasso
from src.evaluation import evaluate_solution


LAMBDA_FRACTIONS = [
    0.0001, 0.0003, 0.001,
    0.003, 0.01, 0.03,
    0.1, 0.3, 1.0,
]


def regularization_grid(A_train, b_train):
    """
    Construct a data-scaled LASSO regularization grid.

    For the objective
        0.5 * ||A_train @ x - b_train||^2 + lambda * ||x||_1

    lambda_max = ||A_train.T @ b_train||_infinity
    is the threshold above which the zero vector is optimal.
    """

    lambda_max = float(
        np.max(np.abs(A_train.T @ b_train))
    )

    if lambda_max <= np.finfo(float).eps:
        return [0.0]

    return [
        fraction * lambda_max
        for fraction in LAMBDA_FRACTIONS
    ]

RANDOM_SEEDS = [42, 43, 44]
TEST_SIZE = 0.20
VALIDATION_FRACTION = 0.25


def effective_condition_number(A):
    """Condition number over the nonzero singular-value spectrum."""
    singular_values = np.linalg.svd(A, compute_uv=False)
    rank = np.linalg.matrix_rank(A)

    if rank == 0:
        return float("inf"), rank

    return float(singular_values[0] / singular_values[rank - 1]), rank


def split_three_way(A, b, random_state):
    """Create training, validation, and test partitions."""

    A_train_val, A_test, b_train_val, b_test = train_test_split(
        A,
        b,
        test_size=TEST_SIZE,
        random_state=random_state,
    )

    A_train, A_val, b_train, b_val = train_test_split(
        A_train_val,
        b_train_val,
        test_size=VALIDATION_FRACTION,
        random_state=random_state + 10000,
    )

    return (
        A_train, A_val, A_train_val, A_test,
        b_train, b_val, b_train_val, b_test,
    )



def tune_admm_lambda(A_train, b_train, A_val, b_val, rho):
    """
    Select ADMM regularization using the one-standard-error rule.

    First find the candidate with minimum validation MSE.
    Then select the largest lambda within one standard error
    of that minimum, preferring a simpler sparse solution.
    """

    candidates = []
    tuning_start = perf_counter()

    for lam in regularization_grid(A_train, b_train):
        result = admm_lasso(
            A_train,
            b_train,
            lam=lam,
            rho=rho,
        )

        x_est = result["solution"]

        # Individual squared validation errors.
        squared_errors = (A_val @ x_est - b_val) ** 2

        validation_mse = float(np.mean(squared_errors))

        # Standard error of the validation MSE estimate.
        validation_se = float(
            np.std(squared_errors, ddof=1) / np.sqrt(len(squared_errors))
        )

        estimated_nonzeros = int(
            np.count_nonzero(np.abs(x_est) > 1e-3)
        )

        candidates.append({
            "lambda": lam,
            "validation_mse": validation_mse,
            "validation_se": validation_se,
            "estimated_nonzeros": estimated_nonzeros,
            "iterations": result["iterations"],
            "converged": result["converged"],
        })

    converged_candidates = [
        item for item in candidates if item["converged"]
    ]

    if not converged_candidates:
        raise RuntimeError(
            "ADMM did not converge for any lambda candidate."
        )

    # Candidate with the lowest validation error.
    minimum_error_candidate = min(
        converged_candidates,
        key=lambda item: item["validation_mse"],
    )

    # One-standard-error acceptance threshold.
    threshold = (
        minimum_error_candidate["validation_mse"]
        + minimum_error_candidate["validation_se"]
    )

    # Prefer the largest lambda within the acceptable error range.
    acceptable_candidates = [
        item for item in converged_candidates
        if item["validation_mse"] <= threshold
    ]

    best = max(
        acceptable_candidates,
        key=lambda item: (
            item["lambda"],
            -item["estimated_nonzeros"],
            -item["iterations"],
        ),
    )

    for item in candidates:
        item["one_se_threshold"] = threshold
        item["selected"] = item["lambda"] == best["lambda"]

    tuning_runtime = perf_counter() - tuning_start

    print("\\nADMM lambda selection:")
    print(f"Minimum validation MSE: {minimum_error_candidate['validation_mse']:.8f}")
    print(f"One-SE threshold:       {threshold:.8f}")
    print(f"Selected lambda:        {best['lambda']}")
    print(f"Estimated nonzeros:     {best['estimated_nonzeros']}")

    return (
        best["lambda"],
        best["validation_mse"],
        tuning_runtime,
        candidates,
    )


def evaluate_method(
    method,
    result,
    A_train,
    b_train,
    A_test,
    b_test,
    x_true,
    true_support,
):
    """Create a consistent result record for a solver."""

    metrics = evaluate_solution(
        A_train,
        b_train,
        A_test,
        b_test,
        result["solution"],
        x_true,
        true_support=true_support,
    )

    row = {
        "method": method,
        "status": "completed",
        "runtime": result["runtime"],
        "iterations": result["iterations"],
        **metrics,
    }

    if "stopping_code" in result:
        row["stopping_code"] = result["stopping_code"]

    if "preconditioned_condition" in result:
        row["preconditioned_condition"] = (
            result["preconditioned_condition"]
        )

    if "converged" in result:
        row["status"] = (
            "completed" if result["converged"] else "not_converged"
        )
        row["objective"] = result["objective"]
        row["primal_residual"] = result["primal_residual_norm"]
        row["dual_residual"] = result["dual_residual_norm"]

    return row


def run_case(
    scenario_name,
    n_samples,
    n_features,
    n_nonzero=30,
    noise_std=0.01,
    condition_number=100,
    rho=1.0,
    random_state=42,
):
    """Run all baseline methods for one scenario and random seed."""

    A, b, x_true, true_support = generate_sparse_data(
        n_samples=n_samples,
        n_features=n_features,
        n_nonzero=n_nonzero,
        noise_std=noise_std,
        condition_number=condition_number,
        random_state=random_state,
    )

    (
        A_train, A_val, A_train_val, A_test,
        b_train, b_val, b_train_val, b_test,
    ) = split_three_way(A, b, random_state)

    actual_condition, matrix_rank = effective_condition_number(
        A_train_val
    )

    common = {
        "scenario": scenario_name,
        "random_state": random_state,
        "n_samples": n_samples,
        "n_features": n_features,
        "n_nonzero_true": n_nonzero,
        "noise_std": noise_std,
        "requested_condition_number": condition_number,
        "train_rows": A_train.shape[0],
        "validation_rows": A_val.shape[0],
        "final_fit_rows": A_train_val.shape[0],
        "test_rows": A_test.shape[0],
        "matrix_rank": matrix_rank,
        "effective_condition_number": actual_condition,
        "rho": rho,
    }

    rows = []

    # 1. Ordinary LSQR: fit on training + validation data.
    try:
        result = solve_lsqr(A_train_val, b_train_val)

        row = evaluate_method(
            "Ordinary LSQR",
            result,
            A_train_val, b_train_val,
            A_test, b_test,
            x_true, true_support,
        )
        rows.append({**common, **row})

    except (ValueError, np.linalg.LinAlgError) as exc:
        rows.append({
            **common,
            "method": "Ordinary LSQR",
            "status": "failed",
            "error": str(exc),
        })

    # 2. Randomized Gaussian-sketch QR-preconditioned LSQR.
    if A_train_val.shape[0] < n_features:
        rows.append({
            **common,
            "method": "QR-preconditioned LSQR",
            "status": "not_applicable",
            "error": "Requires at least as many training rows as features.",
        })
    elif matrix_rank < n_features:
        rows.append({
            **common,
            "method": "QR-preconditioned LSQR",
            "status": "not_applicable",
            "error": "Final fitting matrix is not full column rank.",
        })
    else:
        try:
            result = qr_preconditioned_lsqr(
                A_train_val,
                b_train_val,
            )

            row = evaluate_method(
                "QR-preconditioned LSQR",
                result,
                A_train_val, b_train_val,
                A_test, b_test,
                x_true, true_support,
            )
            rows.append({**common, **row})

        except (ValueError, np.linalg.LinAlgError) as exc:
            rows.append({
                **common,
                "method": "QR-preconditioned LSQR",
                "status": "failed",
                "error": str(exc),
            })

    # 3. ADMM-LASSO: tune on validation, refit on train + validation.
    try:
        selected_lambda, validation_mse, tuning_runtime, lambda_candidates = (
            tune_admm_lambda(
                A_train,
                b_train,
                A_val,
                b_val,
                rho,
            )
        )

        result = admm_lasso(
            A_train_val,
            b_train_val,
            lam=selected_lambda,
            rho=rho,
        )

        row = evaluate_method(
            "ADMM-LASSO",
            result,
            A_train_val, b_train_val,
            A_test, b_test,
            x_true, true_support,
        )

        row["selected_lambda"] = selected_lambda
        row["validation_mse"] = validation_mse
        row["tuning_runtime"] = tuning_runtime
        row["lambda_candidates"] = str(lambda_candidates)

        rows.append({**common, **row})

    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        rows.append({
            **common,
            "method": "ADMM-LASSO",
            "status": "failed",
            "error": str(exc),
        })


    # 4. CAASR: condition-aware adaptive solver selection.
    try:
        adaptive_start = perf_counter()
        adaptive_candidates = []

        # Candidate 1: ordinary LSQR, fitted on training data.
        candidate = solve_lsqr(A_train, b_train)
        candidate_x = candidate["solution"]
        candidate_errors = (A_val @ candidate_x - b_val) ** 2

        adaptive_candidates.append({
            "method": "Ordinary LSQR",
            "lambda": None,
            "validation_mse": float(np.mean(candidate_errors)),
            "validation_se": float(
                np.std(candidate_errors, ddof=1)
                / np.sqrt(len(candidate_errors))
            ),
            "estimated_nonzeros": int(
                np.count_nonzero(np.abs(candidate_x) > 1e-3)
            ),
            "iterations": candidate["iterations"],
        })

        # Candidate 2: QR-preconditioned LSQR, if eligible.
        train_condition, train_rank = effective_condition_number(A_train)

        qr_eligible = (
            A_train.shape[0] >= n_features
            and train_rank == n_features
        )

        qr_condition_improved = False
        preconditioned_condition = None

        if qr_eligible:
            candidate = qr_preconditioned_lsqr(A_train, b_train)

            preconditioned_condition = candidate[
                "preconditioned_condition"
            ]

            # Retain QR only when preconditioning improves conditioning.
            qr_condition_improved = (
                preconditioned_condition < train_condition
            )

            if qr_condition_improved:
                candidate_x = candidate["solution"]
                candidate_errors = (A_val @ candidate_x - b_val) ** 2

                adaptive_candidates.append({
                    "method": "QR-preconditioned LSQR",
                    "lambda": None,
                    "validation_mse": float(np.mean(candidate_errors)),
                    "validation_se": float(
                        np.std(candidate_errors, ddof=1)
                        / np.sqrt(len(candidate_errors))
                    ),
                    "estimated_nonzeros": int(
                        np.count_nonzero(np.abs(candidate_x) > 1e-3)
                    ),
                    "iterations": candidate["iterations"],
                    "original_condition_number": train_condition,
                    "preconditioned_condition": preconditioned_condition,
                })

        print(f"Training condition number: {train_condition:.4f}")
        print(f"QR condition improved: {qr_condition_improved}")
        if preconditioned_condition is not None:
            print(
                f"Preconditioned condition number: "
                f"{preconditioned_condition:.4f}"
            )
        # Candidates 3 onward: ADMM-LASSO for every lambda.
        for lam in regularization_grid(A_train, b_train):
            candidate = admm_lasso(
                A_train,
                b_train,
                lam=lam,
                rho=rho,
            )

            if not candidate["converged"]:
                continue

            candidate_x = candidate["solution"]
            candidate_errors = (A_val @ candidate_x - b_val) ** 2

            adaptive_candidates.append({
                "method": "ADMM-LASSO",
                "lambda": lam,
                "validation_mse": float(np.mean(candidate_errors)),
                "validation_se": float(
                    np.std(candidate_errors, ddof=1)
                    / np.sqrt(len(candidate_errors))
                ),
                "estimated_nonzeros": int(
                    np.count_nonzero(np.abs(candidate_x) > 1e-3)
                ),
                "iterations": candidate["iterations"],
            })

        if not adaptive_candidates:
            raise RuntimeError("No adaptive candidates were available.")

        # Find the lowest validation-error candidate.
        minimum_candidate = min(
            adaptive_candidates,
            key=lambda item: item["validation_mse"],
        )

        # One-standard-error acceptance threshold.
        adaptive_threshold = (
            minimum_candidate["validation_mse"]
            + minimum_candidate["validation_se"]
        )

        acceptable_candidates = [
            item for item in adaptive_candidates
            if item["validation_mse"] <= adaptive_threshold
        ]

        # Prefer sparsity, then fewer iterations.
        selected_candidate = min(
            acceptable_candidates,
            key=lambda item: (
                item["estimated_nonzeros"],
                item["iterations"],
            ),
        )

        selected_method = selected_candidate["method"]
        selected_lambda = selected_candidate["lambda"]

        # Refit the selected method on training + validation data.
        if selected_method == "Ordinary LSQR":
            final_result = solve_lsqr(A_train_val, b_train_val)

        elif selected_method == "QR-preconditioned LSQR":
            final_result = qr_preconditioned_lsqr(
                A_train_val,
                b_train_val,
            )

        else:
            final_result = admm_lasso(
                A_train_val,
                b_train_val,
                lam=selected_lambda,
                rho=rho,
            )

        adaptive_runtime = perf_counter() - adaptive_start

        adaptive_row = evaluate_method(
            "CAASR",
            final_result,
            A_train_val, b_train_val,
            A_test, b_test,
            x_true, true_support,
        )

        adaptive_row.update({
            "selected_method": selected_method,
            "selected_lambda": selected_lambda,
            "validation_mse": selected_candidate["validation_mse"],
            "one_se_threshold": adaptive_threshold,
            "adaptive_candidate_count": len(adaptive_candidates),
            "adaptive_candidates": str(adaptive_candidates),
            "adaptive_runtime": adaptive_runtime,
            "training_condition_number": train_condition,
        })

        rows.append({**common, **adaptive_row})

        print("\nCAASR selection:")
        print(f"Eligible candidates: {len(adaptive_candidates)}")
        print(f"Selected method:     {selected_method}")
        print(f"Selected lambda:     {selected_lambda}")
        print(f"Validation MSE:     {selected_candidate['validation_mse']:.8f}")
        print(f"One-SE threshold:   {adaptive_threshold:.8f}")

    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        rows.append({
            **common,
            "method": "CAASR",
            "status": "failed",
            "error": str(exc),
        })

    return rows


def save_results(rows, output_path):
    """Save experiment records to CSV."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("Cannot save an empty results collection.")

    fieldnames = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {output_path}")


def create_summary(rows):
    """Calculate mean and standard deviation across successful trials."""

    metrics = [
        "runtime",
        "iterations",
        "test_mse",
        "coefficient_recovery_error",
        "support_precision",
        "support_recall",
        "support_f1",
        "estimated_nonzero_count",
        "selected_lambda",
    ]

    groups = {}

    for row in rows:
        if row["status"] != "completed":
            continue

        key = (row["scenario"], row["method"])
        groups.setdefault(key, []).append(row)

    summary = []

    for (scenario, method), group in groups.items():
        item = {
            "scenario": scenario,
            "method": method,
            "successful_trials": len(group),
        }

        for metric in metrics:
            values = [
                float(row[metric])
                for row in group
                if metric in row and row[metric] not in (None, "")
            ]

            if values:
                item[f"{metric}_mean"] = mean(values)
                item[f"{metric}_std"] = (
                    stdev(values) if len(values) > 1 else 0.0
                )

        summary.append(item)

    return summary


def main():
    print("\nQR-ADMM CAPSTONE: REPEATED BASELINE EXPERIMENTS")
    print("=" * 70)

    scenarios = [
        {
            "name": "Overdetermined",
            "n_samples": 600,
            "n_features": 300,
        },
        {
            "name": "Underdetermined",
            "n_samples": 250,
            "n_features": 300,
        },
    ]

    all_rows = []

    for scenario in scenarios:
        for seed in RANDOM_SEEDS:
            print(
                f"\n{scenario['name']} | "
                f"Random seed: {seed}"
            )
            print("-" * 70)

            rows = run_case(
                scenario_name=scenario["name"],
                n_samples=scenario["n_samples"],
                n_features=scenario["n_features"],
                random_state=seed,
            )

            all_rows.extend(rows)

            for row in rows:
                print(
                    f"{row['method']}: {row['status']}"
                )

                if row["status"] == "completed":
                    print(
                        f"  Test MSE: {row['test_mse']:.8f}"
                    )
                    print(
                        "  Recovery error: "
                        f"{row['coefficient_recovery_error']:.6f}"
                    )
                    print(
                        f"  Iterations: {row['iterations']}"
                    )

                    if "selected_lambda" in row:
                        print(
                            f"  Selected lambda: "
                            f"{row['selected_lambda']}"
                        )

                elif "error" in row:
                    print(f"  Reason: {row['error']}")

    # Preserve the original baseline_results.csv.
    save_results(
        all_rows,
        "experiments/results/baseline_repeated_trials.csv",
    )

    summary = create_summary(all_rows)

    save_results(
        summary,
        "experiments/results/baseline_repeated_summary.csv",
    )

    print("\nRepeated baseline experiments finished.")


if __name__ == "__main__":
    main()
