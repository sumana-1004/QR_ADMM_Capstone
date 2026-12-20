"""Common evaluation metrics for the QR_ADMM_Capstone solvers."""

import numpy as np


def evaluate_solution(
    A_train,
    b_train,
    A_test,
    b_test,
    x_est,
    x_true,
    true_support=None,
    support_threshold=1e-3,
):
    """Evaluate predictions, coefficient recovery, and sparse support recovery.

    Parameters
    ----------
    A_train, A_test : array-like, shape (n_samples, n_features)
        Training and testing design matrices.
    b_train, b_test : array-like
        Training and testing response vectors.
    x_est, x_true : array-like
        Estimated and ground-truth coefficient vectors.
    true_support : array-like of int, optional
        Indices of the genuinely nonzero coefficients. If omitted, inferred
        from nonzero entries of x_true.
    support_threshold : float, default=1e-3
        An estimated coefficient is counted as nonzero when its absolute
        value is strictly greater than this threshold. Report this threshold
        whenever presenting support-recovery metrics.
    """
    A_train = np.asarray(A_train, dtype=float)
    A_test = np.asarray(A_test, dtype=float)
    b_train = np.asarray(b_train, dtype=float).reshape(-1)
    b_test = np.asarray(b_test, dtype=float).reshape(-1)
    x_est = np.asarray(x_est, dtype=float).reshape(-1)
    x_true = np.asarray(x_true, dtype=float).reshape(-1)

    if A_train.ndim != 2 or A_test.ndim != 2:
        raise ValueError("A_train and A_test must be two-dimensional.")
    n_features = A_train.shape[1]
    if A_test.shape[1] != n_features:
        raise ValueError("Training and testing matrices must have equal feature counts.")
    if x_est.size != n_features or x_true.size != n_features:
        raise ValueError("x_est and x_true must match the number of features.")
    if b_train.size != A_train.shape[0] or b_test.size != A_test.shape[0]:
        raise ValueError("Response vector lengths must match their matrix rows.")
    if support_threshold < 0 or not np.isfinite(support_threshold):
        raise ValueError("support_threshold must be finite and non-negative.")

    train_residual = A_train @ x_est - b_train
    test_residual = A_test @ x_est - b_test

    coefficient_error = np.linalg.norm(x_est - x_true) / max(
        np.linalg.norm(x_true), np.finfo(float).eps
    )

    if true_support is None:
        true_support_mask = np.abs(x_true) > 0.0
    else:
        indices = np.asarray(true_support, dtype=int).reshape(-1)
        if np.any(indices < 0) or np.any(indices >= n_features):
            raise ValueError("true_support contains an out-of-range index.")
        true_support_mask = np.zeros(n_features, dtype=bool)
        true_support_mask[indices] = True

    estimated_support_mask = np.abs(x_est) > support_threshold

    true_positives = int(np.count_nonzero(estimated_support_mask & true_support_mask))
    false_positives = int(np.count_nonzero(estimated_support_mask & ~true_support_mask))
    false_negatives = int(np.count_nonzero(~estimated_support_mask & true_support_mask))

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives else 0.0
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "train_mse": float(np.mean(train_residual ** 2)),
        "test_mse": float(np.mean(test_residual ** 2)),
        "train_residual_norm": float(np.linalg.norm(train_residual)),
        "relative_train_residual": float(
            np.linalg.norm(train_residual) / max(np.linalg.norm(b_train), 1e-15)
        ),
        "coefficient_recovery_error": float(coefficient_error),
        "true_nonzero_count": int(np.count_nonzero(true_support_mask)),
        "estimated_nonzero_count": int(np.count_nonzero(estimated_support_mask)),
        "support_threshold": float(support_threshold),
        "support_true_positives": true_positives,
        "support_false_positives": false_positives,
        "support_false_negatives": false_negatives,
        "support_precision": float(precision),
        "support_recall": float(recall),
        "support_f1": float(f1),
    }
