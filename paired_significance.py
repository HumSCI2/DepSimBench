"""Paired participant-level significance tests for multi-model evaluations."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


def align_common_participants(
    model_data: dict[str, pd.DataFrame],
    participant_col: str,
    truth_cols: list[str],
    prediction_cols: list[str],
) -> tuple[list[int], dict[str, pd.DataFrame]]:
    """Return complete, ID-aligned frames on the same cohort for every model."""
    if not model_data:
        raise ValueError("No model data were provided.")

    aligned = {}
    participant_sets = []
    required_cols = truth_cols + prediction_cols
    for model, frame in model_data.items():
        missing_cols = [col for col in [participant_col, *required_cols] if col not in frame]
        if missing_cols:
            raise KeyError(f"{model} is missing required columns: {missing_cols}")
        if frame[participant_col].duplicated().any():
            raise ValueError(f"{model} has duplicate participant IDs.")

        complete = frame.dropna(subset=required_cols).set_index(participant_col)
        aligned[model] = complete
        participant_sets.append(set(complete.index))

    participant_ids = sorted(set.intersection(*participant_sets))
    if not participant_ids:
        raise ValueError("No complete participants are shared by all models.")

    aligned = {model: frame.loc[participant_ids] for model, frame in aligned.items()}
    reference_model = next(iter(aligned))
    reference_truth = aligned[reference_model][truth_cols].to_numpy()
    for model, frame in aligned.items():
        if not np.array_equal(reference_truth, frame[truth_cols].to_numpy(), equal_nan=True):
            raise ValueError(f"Ground truth differs across models for {model}.")

    return participant_ids, aligned


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm family-wise error correction, returned in the original order."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted_sorted = np.maximum.accumulate(
        (len(p_values) - np.arange(len(p_values))) * p_values[order]
    )
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Apply Holm family-wise error correction to a collection of p-values."""
    return _holm_adjust(p_values)


def _bootstrap_mean_difference(
    differences: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> tuple[float, float]:
    indices = rng.integers(0, len(differences), size=(n_bootstrap, len(differences)))
    estimates = differences[indices].mean(axis=1)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(lower), float(upper)


def _mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    return float(binomtest(min(a_only, b_only), n=discordant, p=0.5).pvalue)


def pairwise_prediction_tests(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    metric_functions: dict[str, callable],
    n_permutations: int = 5000,
    n_bootstrap: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Compare paired predictions; use exact McNemar for accuracy, swap tests otherwise.

    Each metric is corrected as its own family of pairwise model comparisons.
    Positive differences mean Model A has a higher metric value.
    """
    rng = np.random.default_rng(seed)
    rows = []
    model_names = list(predictions)
    for metric_name, metric_fn in metric_functions.items():
        for model_a, model_b in combinations(model_names, 2):
            pred_a = np.asarray(predictions[model_a])
            pred_b = np.asarray(predictions[model_b])
            difference = float(metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b))

            boot_indices = rng.integers(0, len(y_true), size=(n_bootstrap, len(y_true)))
            boot_differences = np.asarray([
                metric_fn(y_true[index], pred_a[index])
                - metric_fn(y_true[index], pred_b[index])
                for index in boot_indices
            ])
            ci_low, ci_high = np.quantile(boot_differences, [0.025, 0.975])

            if metric_name.lower() == "accuracy":
                correct_a = pred_a == y_true
                correct_b = pred_b == y_true
                p_value = _mcnemar_exact(correct_a, correct_b)
                test_name = "Exact McNemar"
            else:
                permuted_differences = np.empty(n_permutations, dtype=float)
                for index in range(n_permutations):
                    swap = rng.integers(0, 2, size=len(y_true), dtype=np.int8).astype(bool)
                    perm_a = np.where(swap, pred_b, pred_a)
                    perm_b = np.where(swap, pred_a, pred_b)
                    permuted_differences[index] = (
                        metric_fn(y_true, perm_a) - metric_fn(y_true, perm_b)
                    )
                p_value = float(
                    (1 + np.sum(np.abs(permuted_differences) >= abs(difference)))
                    / (n_permutations + 1)
                )
                test_name = "Paired prediction-swap permutation"

            rows.append({
                "Metric": metric_name,
                "Model A": model_a,
                "Model B": model_b,
                "Difference (A-B)": difference,
                "CI 2.5%": float(ci_low),
                "CI 97.5%": float(ci_high),
                "p-value": p_value,
                "Test": test_name,
            })

    result = pd.DataFrame(rows)
    result["Holm-adjusted p"] = result.groupby("Metric", sort=False)["p-value"].transform(
        lambda values: _holm_adjust(values.to_numpy())
    )
    return result


def pairwise_loss_tests(
    losses: dict[str, np.ndarray],
    metric_name: str,
    n_permutations: int = 10000,
    n_bootstrap: int = 2000,
    seed: int = 2026,
    test_method: str = "sign_flip",
    adjust: bool = True,
) -> pd.DataFrame:
    """Compare per-participant losses with paired tests and bootstrap CIs.

    Positive differences mean Model A has higher (worse) loss than Model B.
    """
    if test_method not in {"sign_flip", "wilcoxon"}:
        raise ValueError("test_method must be 'sign_flip' or 'wilcoxon'.")

    rng = np.random.default_rng(seed)
    rows = []
    for model_a, model_b in combinations(losses, 2):
        loss_a = np.asarray(losses[model_a], dtype=float)
        loss_b = np.asarray(losses[model_b], dtype=float)
        differences = loss_a - loss_b
        observed = float(differences.mean())

        if test_method == "sign_flip":
            signs = rng.choice([-1.0, 1.0], size=(n_permutations, len(differences)))
            permuted_means = (signs * differences).mean(axis=1)
            p_value = float(
                (1 + np.sum(np.abs(permuted_means) >= abs(observed)))
                / (n_permutations + 1)
            )
            test_name = "Paired sign-flip permutation"
        else:
            try:
                p_value = float(wilcoxon(
                    differences, zero_method="pratt", alternative="two-sided", method="auto"
                ).pvalue)
            except ValueError:
                p_value = 1.0
            test_name = "Wilcoxon signed-rank"

        ci_low, ci_high = _bootstrap_mean_difference(differences, rng, n_bootstrap)
        rows.append({
            "Metric": metric_name,
            "Model A": model_a,
            "Model B": model_b,
            "Difference (A-B)": observed,
            "CI 2.5%": ci_low,
            "CI 97.5%": ci_high,
            "p-value": p_value,
            "Test": test_name,
        })

    result = pd.DataFrame(rows)
    if adjust:
        result["Holm-adjusted p"] = _holm_adjust(result["p-value"].to_numpy())
    return result


def pairwise_correctness_tests(
    correct_by_model: dict[str, np.ndarray],
    metric_name: str,
    n_bootstrap: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Compare paired binary outcomes with exact McNemar tests and bootstrap CIs."""
    rng = np.random.default_rng(seed)
    rows = []
    for model_a, model_b in combinations(correct_by_model, 2):
        correct_a = np.asarray(correct_by_model[model_a], dtype=bool)
        correct_b = np.asarray(correct_by_model[model_b], dtype=bool)
        differences = correct_a.astype(float) - correct_b.astype(float)
        ci_low, ci_high = _bootstrap_mean_difference(differences, rng, n_bootstrap)
        rows.append({
            "Metric": metric_name,
            "Model A": model_a,
            "Model B": model_b,
            "Difference (A-B)": float(differences.mean()),
            "CI 2.5%": ci_low,
            "CI 97.5%": ci_high,
            "p-value": _mcnemar_exact(correct_a, correct_b),
            "Test": "Exact McNemar",
        })

    result = pd.DataFrame(rows)
    result["Holm-adjusted p"] = _holm_adjust(result["p-value"].to_numpy())
    return result