
import numpy as np
import scipy.linalg as la
from time import perf_counter


def soft_threshold(v, threshold):
    """Element-wise soft thresholding."""
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0.0)


def admm_lasso(
    A,
    b,
    lam=0.1,
    rho=1.0,
    abs_tol=1e-4,
    rel_tol=1e-3,
    max_iterations=5000,
    x0=None,
    z0=None,
    u0=None
):
    """
    Solve:
        min_x 0.5 * ||A @ x - b||_2^2 + lam * ||x||_1

    using ADMM with variable splitting.
    """

    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)

    if A.ndim != 2:
        raise ValueError("A must be a two-dimensional matrix.")

    m, n = A.shape

    if b.size != m:
        raise ValueError("b must have one entry for each row of A.")

    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
        raise ValueError("A and b must contain only finite values.")

    if lam < 0 or not np.isfinite(lam):
        raise ValueError("lam must be finite and non-negative.")

    if rho <= 0 or not np.isfinite(rho):
        raise ValueError("rho must be finite and positive.")

    if (not np.isfinite(abs_tol) or not np.isfinite(rel_tol)
            or abs_tol <= 0 or rel_tol <= 0):
        raise ValueError("Tolerances must be finite and positive.")

    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    def initial_vector(value, name):
        if value is None:
            return np.zeros(n)

        vector = np.asarray(value, dtype=float).reshape(-1)

        if vector.size != n:
            raise ValueError(f"{name} must have {n} elements.")

        return vector.copy()

    x = initial_vector(x0, "x0")
    z = initial_vector(z0, "z0")
    u = initial_vector(u0, "u0")

    start_time = perf_counter()

    # Precompute the x-update system.
    AtA = A.T @ A
    system_matrix = AtA + rho * np.eye(n)
    chol = la.cho_factor(
        system_matrix,
        lower=True,
        check_finite=False
    )

    Atb = A.T @ b

    primal_residual_norm = np.inf
    dual_residual_norm = np.inf
    converged = False

    for iteration in range(1, max_iterations + 1):

        z_previous = z.copy()

        # STEP 1: x-update
        rhs = Atb + rho * (z - u)

        x = la.cho_solve(
            chol,
            rhs,
            check_finite=False
        )

        # STEP 2: z-update
        z = soft_threshold(
            x + u,
            lam / rho
        )

        # STEP 3: Dual update
        u = u + x - z

        # STEP 4: Convergence calculations
        primal_residual = x - z
        dual_residual = rho * (z - z_previous)

        primal_residual_norm = np.linalg.norm(
            primal_residual
        )

        dual_residual_norm = np.linalg.norm(
            dual_residual
        )

        eps_primal = (
            np.sqrt(n) * abs_tol
            + rel_tol * max(
                np.linalg.norm(x),
                np.linalg.norm(z)
            )
        )

        eps_dual = (
            np.sqrt(n) * abs_tol
            + rel_tol * np.linalg.norm(rho * u)
        )

        if (
            primal_residual_norm <= eps_primal
            and dual_residual_norm <= eps_dual
        ):
            converged = True
            break

    elapsed_time = perf_counter() - start_time

    # Return z as the sparse coefficient estimate.
    x_est = z

    residual = A @ x_est - b
    residual_norm = np.linalg.norm(residual)

    relative_residual = (
        residual_norm / max(np.linalg.norm(b), 1e-15)
    )

    objective_value = (
        0.5 * residual_norm**2
        + lam * np.linalg.norm(x_est, 1)
    )

    return {
        "solution": x_est,
        "runtime": elapsed_time,
        "iterations": iteration,
        "converged": converged,
        "stopping_code": 1 if converged else 0,
        "objective": objective_value,
        "residual_norm": residual_norm,
        "relative_residual": relative_residual,
        "primal_residual_norm": primal_residual_norm,
        "dual_residual_norm": dual_residual_norm,
        "primal_tolerance": eps_primal,
        "dual_tolerance": eps_dual,
        "nonzero_coefficients": int(np.count_nonzero(x_est)),
        "lambda": lam,
        "rho": rho
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

if __name__ == "__main__":

    print("\nADMM-LASSO EXPERIMENT")
    print("=" * 50)

    data = np.load("data/sparse_dataset.npz")

    A_train = data["A_train"]
    b_train = data["b_train"]

    A_test = data["A_test"]
    b_test = data["b_test"]

    x_true = data["x_true"]

    result = admm_lasso(
        A_train,
        b_train,
        lam=0.01,
        rho=1.0
    )

    x_est = result["solution"]

    coefficient_error = (
        np.linalg.norm(x_est - x_true)
        / max(np.linalg.norm(x_true), 1e-15)
    )

    test_mse = np.mean(
        (b_test - A_test @ x_est)**2
    )

    print("\nRESULTS")
    print("-" * 50)

    print("Runtime:", result["runtime"], "seconds")
    print("Iterations:", result["iterations"])
    print("Converged:", result["converged"])
    print("Stopping code:", result["stopping_code"])
    print("Objective:", result["objective"])
    print("Relative residual:", result["relative_residual"])

    print("Primal residual:", result["primal_residual_norm"])
    print("Dual residual:", result["dual_residual_norm"])

    print(
        "Nonzero estimated coefficients:",
        result["nonzero_coefficients"]
    )

    print("Coefficient recovery error:", coefficient_error)
    print("Testing MSE:", test_mse)

    print("\nADMM-LASSO experiment completed.")
