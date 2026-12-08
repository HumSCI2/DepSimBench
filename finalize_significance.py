"""Apply the prespecified joint Holm correction to primary task outcomes."""

from pathlib import Path

import pandas as pd

from paired_significance import holm_adjust


PRIMARY_OUTCOMES = [
    ("Task 1", "Macro-F1", "binary_pairwise_significance.csv"),
    ("Task 2", "Total-score MAE", "severity_pairwise_significance.csv"),
    ("Task 3", "Mean per-participant item MAE", "item_level_macro_mae_significance.csv"),
]


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "evaluation_results"
    result_frames = []
    selected_rows = []

    for task_name, metric_name, filename in PRIMARY_OUTCOMES:
        path = output_dir / filename
        frame = pd.read_csv(path)
        mask = frame["Metric"].eq(metric_name)
        selected = frame.loc[mask].copy()
        if len(selected) != 28:
            raise ValueError(f"Expected 28 {metric_name} comparisons in {path}.")
        selected.insert(0, "Task", task_name)
        selected_rows.append((path, frame, mask, selected))
        result_frames.append(selected)

    primary_results = pd.concat(result_frames, ignore_index=True)
    if len(primary_results) != 84:
        raise ValueError("The primary correction family must contain 84 tests.")

    primary_results["Holm-adjusted p"] = holm_adjust(
        primary_results["p-value"].to_numpy(dtype=float)
    )

    offset = 0
    for path, frame, mask, selected in selected_rows:
        count = len(selected)
        frame.loc[mask, "Holm-adjusted p"] = primary_results[
            "Holm-adjusted p"
        ].iloc[offset:offset + count].to_numpy()
        frame.to_csv(path, index=False)
        significant = int((frame.loc[mask, "Holm-adjusted p"] < 0.05).sum())
        print(f"{selected['Task'].iloc[0]} {selected['Metric'].iloc[0]}: {significant}/28 significant")
        offset += count

    primary_results.to_csv(
        output_dir / "primary_pairwise_significance.csv", index=False
    )
    print("Joint Holm family: 84 pairwise tests across Tasks 1-3.")


if __name__ == "__main__":
    main()