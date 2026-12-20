from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
OUT = RESULTS / "plots"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / "baseline_repeated_summary.csv")

metrics = [
    ("test_mse", "Mean Test MSE", "Test MSE", "01_test_mse.png"),
    ("coefficient_recovery_error", "Coefficient Recovery Error",
     "Relative Recovery Error", "02_recovery_error.png"),
    ("iterations", "Average Solver Iterations",
     "Iterations", "03_iterations.png"),
    ("support_f1", "Support Recovery F1 Score",
     "F1 Score", "04_support_f1.png"),
    ("runtime", "Average Runtime",
     "Runtime (seconds)", "05_runtime.png"),
]

methods = [
    "Ordinary LSQR",
    "QR-preconditioned LSQR",
    "ADMM-LASSO",
    "CAASR",
]

scenarios = ["Overdetermined", "Underdetermined"]

for metric, title, ylabel, filename in metrics:
    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=15, fontweight="bold")

    for ax, scenario in zip(axes, scenarios):
        subset = df[df["scenario"] == scenario].set_index("method")
        available = [m for m in methods if m in subset.index]

        values = [subset.loc[m, mean_col] for m in available]
        errors = [
            subset.loc[m, std_col]
            if pd.notna(subset.loc[m, std_col]) else 0
            for m in available
        ]

        x = np.arange(len(available))
        ax.bar(x, values, yerr=errors, capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(available, rotation=25, ha="right")
        ax.set_title(scenario)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Created {filename}")

# Create a concise experimental interpretation document.
over = df[df["scenario"] == "Overdetermined"].set_index("method")
under = df[df["scenario"] == "Underdetermined"].set_index("method")

def value(table, method, column):
    return float(table.loc[method, column])

def improvement(baseline, proposed):
    return (baseline - proposed) / baseline * 100

mse_over = improvement(
    value(over, "Ordinary LSQR", "test_mse_mean"),
    value(over, "ADMM-LASSO", "test_mse_mean")
)
mse_under = improvement(
    value(under, "Ordinary LSQR", "test_mse_mean"),
    value(under, "ADMM-LASSO", "test_mse_mean")
)
iteration_ratio = (
    value(over, "Ordinary LSQR", "iterations_mean")
    / value(over, "QR-preconditioned LSQR", "iterations_mean")
)

report = f"""# Experimental Results Summary

## Experimental configuration

- Two problem settings: overdetermined (600 x 300) and underdetermined (250 x 300).
- Three random seeds per setting: 42, 43, and 44.
- Four reported methods: ordinary LSQR, QR-preconditioned LSQR,
  ADMM-LASSO, and CAASR.
- Results are evaluated using held-out test data.

## Main findings

1. ADMM-LASSO reduces mean test MSE by {mse_over:.2f}% relative
   to ordinary LSQR in the overdetermined setting.
2. ADMM-LASSO reduces mean test MSE by {mse_under:.2f}% relative
   to ordinary LSQR in the underdetermined setting.
3. QR-preconditioned LSQR uses approximately {iteration_ratio:.2f}
   times fewer iterations than ordinary LSQR in the overdetermined setting.
4. QR preconditioning is not applicable to the underdetermined
   setting under the current full-column-rank eligibility condition.
5. CAASR selects ADMM-LASSO in all six trials. Consequently,
   its test metrics match ADMM-LASSO in these experiments.

## Limitations

- Only three random seeds were evaluated per scenario.
- CAASR did not outperform its selected ADMM-LASSO candidate.
- The support estimates contain more nonzero coefficients than
  the ground-truth sparsity of 30.
- Runtime measurements are hardware- and execution-dependent.
- These results support conclusions about the tested synthetic
  settings, not unrestricted real-world generalization.

## Generated figures

See the plots directory for test MSE, coefficient recovery,
iterations, support F1, and runtime comparisons.
"""

(RESULTS / "results_interpretation.md").write_text(report)

print("\nAll plots saved to:", OUT)
print("Results interpretation saved.")
print("\nExperiment visualization complete.")
