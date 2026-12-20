
import numpy as np
import scipy.linalg as la

from scipy.sparse.linalg import lsqr, LinearOperator
from time import perf_counter


def qr_preconditioned_lsqr(
    A,
    b,
    sketch_rows=None,
    atol=1e-10,
    btol=1e-10,
    max_iterations=5000,
    random_state=42
):
    """
    Solve least squares using randomized QR
    right preconditioning followed by LSQR.

    Original problem:
        min_x 0.5 * ||A @ x - b||^2

    Transformed problem:
        min_y 0.5 * ||A @ inv(R) @ y - b||^2

    Recover:
        x = inv(R) @ y
    """

    m, p = A.shape

    if m < p:
        raise ValueError(
            "This implementation requires m >= p."
        )

    if np.linalg.matrix_rank(A) < p:
        raise ValueError(
            "A must have full column rank."
        )

    if sketch_rows is None:
        sketch_rows = min(
            m, max(p + 20, int(1.5 * p))
        )

    if sketch_rows < p or sketch_rows > m:
        raise ValueError("Invalid sketch dimension.")

    start_time = perf_counter()

    # STEP 1: Generate Gaussian randomized sketch

    rng = np.random.default_rng(random_state)

    S = rng.standard_normal(
        (sketch_rows, m)
    ) / np.sqrt(sketch_rows)

    # STEP 2: Apply sketch to design matrix

    A_sketch = S @ A

    # STEP 3: QR factorization

    _, R = la.qr(
        A_sketch,
        mode="economic"
    )

    # Check numerical nonsingularity

    if np.min(np.abs(np.diag(R))) < 1e-12:
        raise np.linalg.LinAlgError(
            "R is numerically singular."
        )

    # STEP 4: Construct matrix-free operator
    #
    # A_p @ y = A @ solve(R, y)
    #
    # This avoids explicitly calculating R inverse.

    def matvec(y):

        x = la.solve_triangular(
            R,
            y,
            lower=False
        )

        return A @ x

    # Adjoint operation:
    #
    # A_p.T @ v = R.T^{-1} @ A.T @ v

    def rmatvec(v):

        rhs = A.T @ v

        return la.solve_triangular(
            R.T,
            rhs,
            lower=True
        )

    A_p = LinearOperator(
        shape=(m, p),
        matvec=matvec,
        rmatvec=rmatvec,
        dtype=np.float64
    )

    # STEP 5: Solve transformed problem using LSQR

    result = lsqr(
        A_p,
        b,
        atol=atol,
        btol=btol,
        iter_lim=max_iterations
    )

    y_est = result[0]

    # STEP 6: Recover original coefficients

    x_est = la.solve_triangular(
        R,
        y_est,
        lower=False
    )

    elapsed_time = perf_counter() - start_time

    # STEP 7: Calculate original-system residual

    residual = A @ x_est - b

    relative_residual = (
        np.linalg.norm(residual)
        / max(np.linalg.norm(b), 1e-15)
    )

    # STEP 8: Calculate conditioning

    original_condition = np.linalg.cond(A)

    preconditioned_condition = np.linalg.cond(
        A @ la.solve_triangular(
            R,
            np.eye(p),
            lower=False
        )
    )

    return {
        "solution": x_est,
        "iterations": result[2],
        "stopping_code": result[1],
        "runtime": elapsed_time,
        "relative_residual": relative_residual,
        "original_condition": original_condition,
        "preconditioned_condition": preconditioned_condition,
        "R": R
    }


# ======================================================
# MAIN EXPERIMENT
# ======================================================

if __name__ == "__main__":

    print("\nQR-PRECONDITIONED LSQR EXPERIMENT")
    print("=" * 50)

    data = np.load("data/sparse_dataset.npz")

    A = data["A_train"]
    b = data["b_train"]
    x_true = data["x_true"]

    print("\nOriginal matrix shape:", A.shape)

    result = qr_preconditioned_lsqr(A, b)

    x_est = result["solution"]
    # Calculate testing prediction error

    A_test = data["A_test"]
    b_test = data["b_test"]

    test_prediction = A_test @ x_est

    test_mse = np.mean(
    (b_test - test_prediction) ** 2
    )

    coefficient_error = (
        np.linalg.norm(x_est - x_true)
        / max(np.linalg.norm(x_true), 1e-15)
    )

    print("\nRESULTS")
    print("-" * 50)

    print(
        "Original condition number:",
        result["original_condition"]
    )

    print(
        "Preconditioned condition number:",
        result["preconditioned_condition"]
    )

    print(
        "Iterations:",
        result["iterations"]
    )

    print(
        "Stopping code:",
        result["stopping_code"]
    )

    print(
    "Testing MSE:",
    test_mse
    )

    print(
        "Runtime:",
        result["runtime"],
        "seconds"
    )

    print(
        "Relative residual:",
        result["relative_residual"]
    )

    print(
        "Coefficient recovery error:",
        coefficient_error
    )

    print("\nQR-preconditioned LSQR completed.")
