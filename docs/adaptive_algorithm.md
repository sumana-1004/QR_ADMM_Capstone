# CAASR: Condition-Aware Adaptive Sparse Regression

## 1. Framework Overview

CAASR is an adaptive candidate-selection framework for sparse linear regression.

It evaluates solver candidates using matrix structure, condition-number improvement, validation prediction error, estimated support size, and iteration count.

The framework considers:

1. Ordinary LSQR.
2. Randomized Gaussian-sketch QR-preconditioned LSQR.
3. ADMM-LASSO with data-scaled regularization candidates.

The framework does not assume that one solver is universally best.

## 2. Inputs and Outputs

### Inputs

- Training matrix and response: A_train, b_train.
- Validation matrix and response: A_val, b_val.
- Numerical solver tolerances.
- ADMM penalty parameter and convergence settings.
- Data-scaled regularization fractions.

### Outputs

- Selected solver.
- Selected regularization parameter, if applicable.
- Estimated coefficient vector.
- Validation selection metrics.
- Final test metrics after refitting.

## 3. Structural and Conditioning-Based Eligibility

Let A_train have dimensions m_train by n.

Ordinary LSQR is considered for supported matrix structures.

QR-preconditioned LSQR is structurally eligible only when:

m_train >= n

and

rank(A_train) = n.

The effective condition number is:

kappa_eff(A) = sigma_max(A) / sigma_min_positive(A).

For an eligible matrix, the QR-preconditioned condition number is compared with the original condition number.

The QR candidate is retained only if:

kappa( A_train R^(-1) ) < kappa( A_train ).

This prevents the adaptive procedure from including QR preconditioning when it does not improve the measured condition number.

ADMM-LASSO is considered for both overdetermined and underdetermined systems.

## 4. Data-Scaled Regularization Grid

For the LASSO objective:

0.5 * ||A_train x - b_train||_2^2
+ lambda * ||x||_1,

calculate:

lambda_max = ||A_train.T @ b_train||_infinity.

The implemented fractions are:

[0.0001, 0.0003, 0.001, 0.003, 0.01,
 0.03, 0.1, 0.3, 1.0]

Each regularization candidate is:

lambda_j = fraction_j * lambda_max.

All grid calculations use training data only.

## 5. Candidate Generation and Evaluation

### 5.1 Ordinary LSQR

Fit ordinary LSQR using the training partition.

Evaluate its validation squared errors and record its validation MSE, standard-error estimate, support size, and iteration count.

### 5.2 QR-Preconditioned LSQR

If the training matrix is tall and full column rank, construct the Gaussian-sketch QR preconditioner.

Retain the candidate only if the preconditioned condition number is smaller than the original condition number.

Evaluate the retained candidate on validation data.

### 5.3 ADMM-LASSO

For each regularization candidate:

1. Fit ADMM-LASSO using training data.
2. Check convergence.
3. Discard candidates that do not converge.
4. Evaluate validation squared errors.
5. Record validation MSE, standard-error estimate, estimated support size, and iterations.

Only converged ADMM solutions are included in adaptive selection.

## 6. Validation Selection

For each candidate M, calculate:

E_bar(M) = mean validation squared error.

SE(M) = sample_std(validation squared errors) / sqrt(m_val).

Identify:

M_min = argmin_M E_bar(M).

Set the acceptance threshold:

T = E_bar(M_min) + SE(M_min).

Construct:

C = {M : E_bar(M) <= T}.

Select:

M_star = argmin_(M in C)
         (estimated support size, iteration count).

The selection prioritizes a smaller estimated support among candidates whose validation error is within the threshold of the best candidate.

This is a practical heuristic. Its statistical behaviour depends on the validation observations and should not be interpreted as a formal cross-validation guarantee.

If no adaptive candidates are available, the implementation raises an error rather than silently reporting a selected solver.

## 7. Final Refit and Test Evaluation

After selecting the method:

1. Combine training and validation partitions.
2. Refit the selected solver on the combined data.
3. Preserve the selected regularization parameter when ADMM-LASSO is selected.
4. Evaluate the final coefficient estimate on the untouched test partition.
5. Record test MSE, coefficient recovery error, support metrics, runtime, and iterations.

The test partition is not used for candidate selection.

## 8. Pseudocode

INPUT:
    Training data (A_train, b_train)
    Validation data (A_val, b_val)

INITIALIZE:
    Candidate set C = empty

FIT ordinary LSQR on training data
EVALUATE validation error and support
ADD candidate to C

CALCULATE training matrix rank and condition number

IF m_train >= n AND rank(A_train) = n:
    COMPUTE Gaussian-sketch QR preconditioner
    CALCULATE preconditioned condition number

    IF preconditioned condition < original condition:
        FIT QR-preconditioned LSQR
        EVALUATE validation error and support
        ADD candidate to C

CALCULATE data-scaled lambda grid

FOR each lambda in the grid:
    FIT ADMM-LASSO on training data

    IF ADMM converged:
        EVALUATE validation error and support
        ADD candidate to C

FIND minimum-validation-MSE candidate
CALCULATE one-standard-error acceptance threshold
FILTER candidates within threshold
SELECT minimum estimated support
BREAK TIES USING iteration count

REFIT selected method on training + validation data
EVALUATE once on test data

OUTPUT:
    Selected method and parameters
    Final coefficient estimate
    Evaluation metrics

## 9. Experimental Findings and Limitations

The current implementation was evaluated using three random seeds in each of two synthetic problem settings:

- Overdetermined: 600 observations and 300 features.
- Underdetermined: 250 observations and 300 features.

The experiments showed:

- QR preconditioning reduced LSQR iteration counts in the tested overdetermined setting.
- QR preconditioning was excluded from the underdetermined candidate set.
- ADMM-LASSO achieved lower test prediction error than ordinary LSQR in both tested settings.
- CAASR selected ADMM-LASSO in all six trials.

Consequently, CAASR matched ADMM-LASSO in the current experiments. These results demonstrate the operation of the candidate-selection procedure but do not establish that CAASR outperforms its strongest individual candidate.

Further experiments with different noise levels, sparsity levels, matrix conditioning, and problem dimensions are needed to assess whether adaptive selection provides additional benefits.

## 10. Scope of the Contribution

The current contribution is an implemented condition-aware solver-selection and validation-based sparse-regression workflow.

The framework combines:

- Structural eligibility checks.
- Condition-number-based QR candidate filtering.
- Data-scaled LASSO regularization.
- Validation-based candidate selection.
- Sparsity-aware tie-breaking.
- Final refitting without test-data leakage.

The novelty and generality of this combination must be established through a careful comparison with related methods. The current experiments do not, by themselves, prove theoretical optimality or superiority over ADMM-LASSO.
