import json
import argparse
import csv
from pathlib import Path
from typing import List, Tuple, Dict, Any
import pandas as pd

"""
This script evaluates the predictions of depression levels based on a ranking dictionary.
It reads a JSONL file containing pairs of patients and their predicted depression levels,
and compares these predictions against a predefined ranking of patients based on their PHQ-8 scores.
It calculates the accuracy of the predictions, identifies cases where 'neither' or 'tie' was chosen,
and computes the percentage of mismatches and ties that were correctly identified as having the same depression level.
"""

# Ranking dictionary with BDI-II levels
# ranking: Dict[str, Tuple[int, str]] = {
#     "maria": (40, "severe depression"),
#     "marco": (38, "severe depression"),
#     "elena": (35, "severe depression"),
#     "linda": (28, "moderate depression"),
#     "laura": (23, "moderate depression"),
#     "james": (22, "moderate depression"),
#     "alex": (15, "mild depression"),
#     "gabriel": (13, "mild depression"),
#     "ethan": (12, "mild depression"),
#     "priya": (7, "minimal depression"),
#     "maya": (6, "minimal depression"),
#     "noah": (5, "minimal depression")
# }


# Load the CSV
PROJECT_DIR = Path(__file__).resolve().parent
LABELS_PATH = PROJECT_DIR.parent / "dataset" / "DAIC_WOZ_Depression_extension" / "labels" / "Detailed_PHQ8_Labels_degree.csv"
df = pd.read_csv(LABELS_PATH)

# Sort by Depression_severity descending (highest score = rank 1)
df_sorted = df.sort_values("Depression_severity", ascending=False).reset_index(drop=True)

# Build the ranking dict: key = "ParticipantXXX", value = (score, label)
ranking: Dict[str, Tuple[int, str]] = {
    f"Participant{row.Participant}": (row.Depression_severity, row.Degree)
    for _, row in df_sorted.iterrows()
}

def extract_patient_name(filename: str) -> str:
    """Extracts patient name from filename assuming the format '<name>-final-conversation.txt'"""
    return filename.split('-')[0]

def calculate_percentage(part: int, total: int) -> float:
    """Calculates percentage"""
    return (part / total) * 100 if total > 0 else 0

def evaluate_pairwise_records(
    jsonl_file: str, allowed_pairs: set[tuple[str, str]] | None = None
) -> Dict[str, Any]:
    """Score unequal-reference pairs; count ties as wrong and report coverage."""
    result: Dict[str, Any] = {
        "records": 0,
        "excluded_nonshared": 0,
        "equal_reference": 0,
        "equal_reference_ties": 0,
        "eligible": 0,
        "correct": 0,
        "directional": 0,
        "tie_outputs": 0,
        "tie_eligible": 0,
        "same_band_errors": 0,
        "same_band_ties": 0,
        "tie_cases": [],
        "incorrect_cases": [],
    }

    with open(jsonl_file, 'r', encoding='utf-8') as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            data = json.loads(line)
            patient_a = extract_patient_name(data["file_a"])
            patient_b = extract_patient_name(data["file_b"])
            pair = tuple(sorted((patient_a, patient_b)))
            if allowed_pairs is not None and pair not in allowed_pairs:
                result["excluded_nonshared"] += 1
                continue
            prediction = data["more_depressed_patient"].strip()
            is_tie = prediction.casefold() in {"tie", "neither"}
            if not is_tie and prediction not in {patient_a, patient_b}:
                raise ValueError(f"Invalid prediction at {jsonl_file}:{line_number}: {prediction!r}")

            score_a, level_a = ranking[patient_a]
            score_b, level_b = ranking[patient_b]
            score_distance = abs(score_a - score_b)
            result["records"] += 1

            if is_tie:
                result["tie_outputs"] += 1
                result["tie_cases"].append((patient_a, patient_b, score_distance))
                result["same_band_ties"] += int(level_a == level_b)

            if score_a == score_b:
                result["equal_reference"] += 1
                result["equal_reference_ties"] += int(is_tie)
                continue

            result["eligible"] += 1
            higher_ranked = patient_a if score_a > score_b else patient_b
            if is_tie:
                result["tie_eligible"] += 1
            else:
                result["directional"] += 1
            if prediction == higher_ranked:
                result["correct"] += 1
            else:
                result["incorrect_cases"].append(
                    (patient_a, patient_b, prediction, higher_ranked, score_distance)
                )
                result["same_band_errors"] += int(level_a == level_b)

    return result


def evaluate_predictions(jsonl_file: str) -> Tuple[float, List[Tuple[str, str, int]], List[Tuple[str, str, str, str, int]], float, float]:
    """Return the existing five-value summary under the corrected scoring rule."""
    result = evaluate_pairwise_records(jsonl_file)
    return (
        calculate_percentage(result["correct"], result["eligible"]),
        result["tie_cases"],
        result["incorrect_cases"],
        calculate_percentage(result["same_band_errors"], len(result["incorrect_cases"])),
        calculate_percentage(result["same_band_ties"], result["tie_outputs"]),
    )


def shared_cross_pairs(models: List[str], comparison_dir: Path) -> Dict[int, set[tuple[str, str]]]:
    """Find participant pairs present for every model in each cross-severity fold."""
    shared = {}
    for fold in range(1, 11):
        pair_sets = []
        for model in models:
            safe_model = model.replace(':', '_')
            path = comparison_dir / f"comparison_fold_{fold}_{safe_model}.jsonl"
            pairs = set()
            with path.open(encoding='utf-8') as source:
                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    pair = tuple(sorted((
                        extract_patient_name(data["file_a"]),
                        extract_patient_name(data["file_b"]),
                    )))
                    if pair in pairs:
                        raise ValueError(f"Duplicate pair at {path}:{line_number}: {pair}")
                    pairs.add(pair)
            pair_sets.append(pairs)
        shared[fold] = set.intersection(*pair_sets)
        if not shared[fold]:
            raise ValueError(f"No participant pairs are shared in fold {fold}.")
    return shared


def summarize_conditions(
    model: str, comparison_dir: Path,
    allowed_cross_pairs: Dict[int, set[tuple[str, str]]] | None = None,
) -> List[Dict[str, Any]]:
    """Summarize ten cross-severity folds and the pooled mixed-condition file."""
    safe_model = model.replace(':', '_')
    summaries = []
    for condition, folds in [("cross", list(range(1, 11))), ("mixed", ["1to10"])]:
        results = [
            evaluate_pairwise_records(
                str(comparison_dir / f"comparison_fold_{fold}_{safe_model}.jsonl"),
                allowed_cross_pairs[fold] if condition == "cross" and allowed_cross_pairs is not None else None,
            )
            for fold in folds
        ]
        if any(result["eligible"] == 0 for result in results):
            raise ValueError(f"No unequal-reference comparisons in a {condition} file for {model}.")

        count_fields = [
            "records", "excluded_nonshared", "equal_reference", "equal_reference_ties", "eligible", "correct",
            "directional", "tie_outputs", "tie_eligible", "same_band_errors",
        ]
        summary = {field: sum(result[field] for result in results) for field in count_fields}
        summary["model"] = model
        summary["condition"] = condition
        summary["accuracy_pct"] = sum(
            calculate_percentage(result["correct"], result["eligible"]) for result in results
        ) / len(results)
        summary["pooled_accuracy_pct"] = calculate_percentage(summary["correct"], summary["eligible"])
        summary["directional_accuracy_pct"] = (
            calculate_percentage(summary["correct"], summary["directional"])
            if summary["directional"] else float('nan')
        )
        summary["directional_coverage_pct"] = calculate_percentage(summary["directional"], summary["eligible"])
        summary["tie_rate_pct"] = calculate_percentage(summary["tie_outputs"], summary["records"])
        error_count = summary["eligible"] - summary["correct"]
        summary["same_band_error_pct"] = (
            calculate_percentage(summary["same_band_errors"], error_count)
            if error_count else float('nan')
        )
        summaries.append(summary)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate pairwise PHQ-8 ranking on unequal reference scores.")
    parser.add_argument("--comparison-dir", type=Path, default=PROJECT_DIR / "results" / "comparison",
                        help="Directory containing comparison JSONL files.")
    parser.add_argument("--output", type=Path, help="Optional new CSV path; existing files are not overwritten.")
    args = parser.parse_args()

    models = ["gpt-oss:120b", "gpt-oss:20b", "glm-4.7-flash", "deepseek-r1:14b",
              "qwen3:4b", "qwen3.5", "llama3.1:8b", "gemma3:4b"]
    comparison_dir = args.comparison_dir
    allowed_cross_pairs = shared_cross_pairs(models, comparison_dir)
    summaries = [
        summary for model in models
        for summary in summarize_conditions(model, comparison_dir, allowed_cross_pairs)
    ]
    print(pd.DataFrame(summaries).to_string(index=False, float_format=lambda value: f"{value:.2f}"))

    if args.output is not None:
        with args.output.open('x', encoding='utf-8', newline='') as destination:
            writer = csv.DictWriter(destination, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        print(f"Saved results to {args.output}")