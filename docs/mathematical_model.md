# Mathematical Model: QR-Preconditioned and Adaptive Sparse Regression

## 1. Problem Definition

We investigate sparse linear regression:

\[
b=Ax^*+\epsilon
\]

where:

- \(A\in\mathbb{R}^{m\times n}\) is the design matrix.
- \(b\in\mathbb{R}^{m}\) is the observed response.
- \(x^*\in\mathbb{R}^{n}\) is the unknown coefficient vector.
- \(\epsilon\in\mathbb{R}^{m}\) is measurement noise.

We assume:

\[
\epsilon\sim\mathcal{N}(0,\sigma^2 I)
\]

and a sparse underlying coefficient vector:

\[
\|x^*\|_0=s,\qquad s\ll n.
\]

The objective is to recover the underlying coefficients and predict unseen responses while studying the effects of matrix dimensions, conditioning, sparsity, and noise.

## 2. Problem Characteristics

The principal problem parameters are:

- Number of observations \(m\).
- Number of features \(n\).
- True sparsity \(s\).
- Noise standard deviation \(\sigma\).
- Matrix rank \(\operatorname{rank}(A)\).

The effective condition number is defined as:

\[
\kappa_{\mathrm{eff}}(A)
=
\frac{\sigma_{\max}(A)}
{\sigma_{\min}^{+}(A)}
\]

where \(\sigma_{\min}^{+}(A)\) is the smallest nonzero singular value.

Two matrix structures are considered:

1. Overdetermined: \(m>n\).
2. Underdetermined: \(m<n\).

The distinction matters because a full-column-rank QR right preconditioner requires at least as many rows as columns.

## 3. Baseline Optimization Methods

### 3.1 Ordinary Least Squares using LSQR

The least-squares objective is:

\[
\hat{x}_{LS}
=
\arg\min_x \frac{1}{2}\|Ax-b\|_2^2.
\]

LSQR iteratively solves this problem using matrix-vector products. It does not explicitly impose coefficient sparsity.

For an underdetermined system, the least-squares problem can have multiple solutions. The implementation uses the LSQR solver's resulting estimate; it does not impose an L1 penalty.

### 3.2 Randomized QR-Preconditioned LSQR

For a tall, full-column-rank matrix, construct a Gaussian sketch:

\[
S\in\mathbb{R}^{d\times m},\qquad d\geq n.
\]

The sketched matrix is factorized:

\[
SA=QR
\]

where \(Q\) has orthonormal columns and \(R\) is invertible and upper triangular.

Define:

\[
A_p=AR^{-1}.
\]

Solve the transformed least-squares problem:

\[
\hat{y}
=
\arg\min_y \|AR^{-1}y-b\|_2^2.
\]

Recover the original coefficients:

\[
\hat{x}_{QR}=R^{-1}\hat{y}.
\]

Since the transformation is invertible, this preserves the original least-squares minimizer. Its purpose is to improve numerical conditioning and potentially reduce iterative solver work.

The implementation checks:

\[
m\geq n,\qquad \operatorname{rank}(A)=n.
\]

It also compares the original and preconditioned condition numbers. QR is retained as an adaptive candidate only when:

\[
\kappa(AR^{-1})<\kappa(A).
\]

Thus, structural eligibility alone does not guarantee that QR is selected.

### 3.3 LASSO Regression

To encourage sparse coefficient estimates, consider:

\[
\hat{x}_{\lambda}
=
\arg\min_x
\left[
\frac{1}{2}\|Ax-b\|_2^2+
\lambda\|x\|_1
\right],
\]

where:

\[
\|x\|_1=\sum_{j=1}^{n}|x_j|,
\qquad \lambda\geq 0.
\]

The L1 penalty encourages coefficients to become exactly zero.

Unlike ordinary least squares, LASSO changes the optimization objective itself. Therefore, LSQR and LASSO results are compared using common prediction and coefficient-recovery metrics, rather than assuming that they minimize the same objective.

### 3.4 ADMM Solution of LASSO

Introduce an auxiliary variable \(z\):

\[
\min_{x,z}
\frac{1}{2}\|Ax-b\|_2^2+\lambda\|z\|_1
\]

subject to:

\[
x-z=0.
\]

The scaled augmented Lagrangian is:

\[
L_\rho(x,z,u)
=
\frac{1}{2}\|Ax-b\|_2^2
+\lambda\|z\|_1
+\frac{\rho}{2}\|x-z+u\|_2^2
-\frac{\rho}{2}\|u\|_2^2.
\]

The ADMM updates are:

**Coefficient update**

\[
x^{k+1}
=
(A^TA+\rho I)^{-1}
\left[A^Tb+\rho(z^k-u^k)\right].
\]

**Sparsity update**

\[
z^{k+1}
=
S_{\lambda/\rho}(x^{k+1}+u^k).
\]

**Dual update**

\[
u^{k+1}=u^k+x^{k+1}-z^{k+1}.
\]

The soft-thresholding operator is:

\[
S_\tau(v)
=
\operatorname{sign}(v)\max(|v|-\tau,0).
\]

The algorithm monitors primal and dual residuals and terminates according to its convergence tolerances.

The implementation uses a Cholesky-based factorization for the coefficient update. This is computationally convenient for the tested feature dimensions, although the factorization has a memory and computational cost that can become significant for large feature counts.

## 4. Data-Scaled Regularization

A fixed regularization grid may be unsuitable when the scale of the training data changes.

For the implemented objective:

\[
\frac{1}{2}\|A_{\mathrm{train}}x-b_{\mathrm{train}}\|_2^2
+\lambda\|x\|_1,
\]

the zero vector is optimal when:

\[
\lambda\geq
\lambda_{\max}
=
\|A_{\mathrm{train}}^Tb_{\mathrm{train}}\|_\infty.
\]

The implementation constructs a scale-adaptive candidate grid:

\[
\Lambda
=
\lambda_{\max}
\left\{
0.0001,0.0003,0.001,0.003,0.01,
0.03,0.1,0.3,1.0
\right\}.
\]

The grid is calculated using training data only.

This allows the regularization candidates to adapt to the scale of the particular training problem.

## 5. Proposed CAASR Framework

The proposed Condition-Aware Adaptive Sparse Regression (CAASR) framework combines solver eligibility, conditioning information, validation prediction error, and estimated sparsity.

Its candidate methods are:

1. Ordinary LSQR.
2. Randomized QR-preconditioned LSQR, when eligible and beneficial in condition number.
3. ADMM-LASSO for each converged regularization candidate.

### 5.1 Candidate Evaluation

Each candidate is fitted using training data.

For a candidate coefficient estimate \(\hat{x}\), define the validation squared errors:

\[
e_i=(a_i^T\hat{x}-b_i)^2.
\]

The validation mean squared error is:

\[
\overline{E}
=
\frac{1}{m_{\mathrm{val}}}
\sum_{i=1}^{m_{\mathrm{val}}}e_i.
\]

The implementation estimates the standard error of the mean validation squared error as:

\[
SE=
\frac{s_e}{\sqrt{m_{\mathrm{val}}}},
\]

where \(s_e\) is the sample standard deviation of the individual validation squared errors.

This is an observation-level standard-error estimate, not a repeated-fold cross-validation estimate.

The framework also records:

- Number of estimated nonzero coefficients.
- Solver iterations.
- Runtime.
- Convergence status.
- Validation error.

### 5.2 One-Standard-Error Selection Rule

Let \(M_{\min}\) denote the candidate with the smallest validation MSE.

The acceptance threshold is:

\[
T=
\overline{E}(M_{\min})+SE(M_{\min}).
\]

The acceptable candidate set is:

\[
\mathcal{C}
=
\{M:\overline{E}(M)\leq T\}.
\]

The selected candidate is:

\[
M^*
=
\arg\min_{M\in\mathcal{C}}
\left(
\|\hat{x}_M\|_{0,\mathrm{estimated}},
\operatorname{iterations}(M)
\right).
\]

The first criterion favours fewer estimated nonzero coefficients. The second breaks ties using fewer iterations.

This is a heuristic selection rule that trades a small amount of validation prediction accuracy for a simpler coefficient estimate. It is not a guarantee of optimal support recovery.

### 5.3 Final Refit

After selection, the chosen solver and its parameters are refitted using the combined training and validation data.

The test partition remains untouched until final evaluation.

This separation reduces the risk of using test information during parameter or solver selection.

## 6. Experimental Evaluation

The data is divided into:

- Training partition: solver fitting.
- Validation partition: regularization and candidate selection.
- Test partition: final evaluation.

The following metrics are recorded.

### 6.1 Test Prediction Error

\[
\operatorname{MSE}_{test}
=
\frac{1}{m_{test}}
\|A_{test}\hat{x}-b_{test}\|_2^2.
\]

### 6.2 Coefficient Recovery Error

\[
E_x=
\frac{\|\hat{x}-x^*\|_2}{\|x^*\|_2}.
\]

### 6.3 Support Recovery

Using the common threshold \(10^{-3}\):

\[
\hat{S}=\{j:|\hat{x}_j|>10^{-3}\}.
\]

Support precision, recall, and F1-score are computed against the true support.

### 6.4 Computational Metrics

Runtime and iteration count are recorded to compare computational behaviour.

## 7. Research Objective

The research investigates:

Can a condition-aware adaptive selection strategy combining iterative least-squares solving, randomized QR preconditioning, and validation-selected sparse regularization provide a useful balance between prediction accuracy, coefficient recovery, sparsity, and computational cost?

The framework is compared with ordinary LSQR, QR-preconditioned LSQR, and ADMM-LASSO using repeated experiments.

The framework's effectiveness is assessed from experimental evidence. No performance advantage is assumed in advance.
