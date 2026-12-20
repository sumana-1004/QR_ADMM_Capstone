
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path


def generate_sparse_data(
    n_samples=600,
    n_features=300,
    n_nonzero=30,
    noise_std=0.01,
    condition_number=100,
    random_state=42
):
    """
    Generate a controlled sparse regression problem.

    Mathematical model:
        b = A @ x_true + noise

    Matrix construction:
        A = U @ Sigma @ V.T

    Supports both:
        n_samples >= n_features (overdetermined)
        n_samples < n_features (underdetermined)
    """

    # STEP 1: Validate inputs

    if n_samples < 2:
        raise ValueError("n_samples must be at least 2.")

    if n_features < 1:
        raise ValueError("n_features must be positive.")

    if not 1 <= n_nonzero <= n_features:
        raise ValueError("Invalid sparsity level.")

    if not np.isfinite(condition_number) or condition_number < 1:
        raise ValueError("condition_number must be finite and >= 1.")

    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and non-negative.")

    rng = np.random.default_rng(random_state)

    # STEP 2: Determine the number of nonzero singular values

    r = min(n_samples, n_features)

    # STEP 3: Generate orthonormal matrices

    U_random = rng.standard_normal((n_samples, r))
    V_random = rng.standard_normal((n_features, r))

    U, _ = np.linalg.qr(U_random, mode="reduced")
    V, _ = np.linalg.qr(V_random, mode="reduced")

    # STEP 4: Construct controlled singular values

    singular_values = np.geomspace(
        1.0,
        1.0 / condition_number,
        r
    )

    # STEP 5: Construct design matrix

    A = (U * singular_values) @ V.T

    # STEP 6: Generate sparse ground-truth coefficients

    x_true = np.zeros(n_features)

    important_indices = rng.choice(
        n_features,
        size=n_nonzero,
        replace=False
    )

    x_true[important_indices] = rng.uniform(
        low=-3.0,
        high=3.0,
        size=n_nonzero
    )

    # STEP 7: Generate Gaussian noise

    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=n_samples
    )

    # STEP 8: Generate response vector

    b = A @ x_true + noise

    return A, b, x_true, important_indices


if __name__ == "__main__":

    print("\nGENERATING CONTROLLED SPARSE DATA\n")

    A, b, x_true, important_indices = generate_sparse_data(
        n_samples=600,
        n_features=300,
        n_nonzero=30,
        noise_std=0.01,
        condition_number=100,
        random_state=42
    )

    # Split observations into training and testing sets

    A_train, A_test, b_train, b_test = train_test_split(
        A,
        b,
        test_size=0.2,
        random_state=42
    )

    # Calculate actual condition numbers

    full_singular_values = np.linalg.svd(
        A, compute_uv=False
    )

    train_singular_values = np.linalg.svd(
        A_train, compute_uv=False
    )

    full_condition = (
        full_singular_values[0] / full_singular_values[-1]
    )

    # Effective condition number uses nonzero singular values.
    train_rank = np.linalg.matrix_rank(A_train)

    effective_train_condition = (
        train_singular_values[0] / train_singular_values[train_rank - 1]
    )

    # Save dataset

    output_folder = Path("data")
    output_folder.mkdir(exist_ok=True)

    np.savez(
        output_folder / "sparse_dataset.npz",
        A=A,
        b=b,
        x_true=x_true,
        important_indices=important_indices,
        A_train=A_train,
        A_test=A_test,
        b_train=b_train,
        b_test=b_test,
        requested_condition_number=100,
        actual_full_condition_number=full_condition,
        actual_train_effective_condition_number=effective_train_condition
    )

    # Display verification results

    print("DATASET GENERATED SUCCESSFULLY")
    print("--------------------------------")

    print("Full matrix shape:", A.shape)
    print("Training matrix shape:", A_train.shape)
    print("Testing matrix shape:", A_test.shape)

    print("Number of true nonzero coefficients:",
          np.count_nonzero(x_true))

    print("Matrix rank:", np.linalg.matrix_rank(A))
    print("Training matrix rank:", train_rank)

    print("Requested condition number:", 100)
    print("Actual full condition number:", full_condition)
    print("Training effective condition number:",
          effective_train_condition)

    print("\nDataset saved at data/sparse_dataset.npz")
