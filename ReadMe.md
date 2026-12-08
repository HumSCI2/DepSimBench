# DepSimBench: Scaling Data-Grounded Patient Simulation and Multi-Task Benchmarking for Depression Assessment via LLMs

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **DepSim** is a pipeline that extracts six-dimensional structured profiles from 275 real E-DAIC participants and generates PHQ-8-consistent synthetic patient–therapist dialogues. It also introduces a four-task benchmark for evaluating LLMs on conversation-based depression screening.

## Overview

<!-- ![DepSim Pipeline](figs/teafigure.png) -->

<p align="left">
  <img src="figs/teafigure.png" width="100%">
</p>

Automated depression screening via conversational AI could help bridge the mental health treatment gap, but progress is held back by the scarcity of clinically annotated dialogue data and the absence of standardized evaluation benchmarks. **DepSim** addresses both gaps:

1. **A profile extraction pipeline** that converts real clinical interview transcripts (E-DAIC) into six-dimensional structured patient profiles.
2. **A multi-LLM dialogue generation engine** that produces PHQ-8-grounded synthetic conversations.
3. **A four-task benchmark** for evaluating LLMs on binary detection, severity regression, per-item symptom prediction, and pairwise severity ranking.

**Study design:** Up to 11,000 synthetic dialogues were requested across 275 participants and eight model pipelines. This target is not a verified count of saved dialogues.

## The Six-Dimensional Patient Profile

Each patient is represented by a structured profile with six dimensions:

| Dimension                                | Description                                                                     |
| ---------------------------------------- | ------------------------------------------------------------------------------- |
| **PHQ-8 Assessment**               | Item-level scores (0–3 per item), total score (0–24), binary depression label |
| **Clinical Indicators**            | Symptom manifestations, anhedonia, energy, psychomotor patterns                 |
| **Memory & Reflection**            | Biographical context, life history, social environment, salient experiences     |
| **Language & Communication Style** | Utterance length, hedging, tense distribution, affective tone                   |
| **Behavioral Constraints**         | Avoidance behaviors, resistance to probing, emotional disclosure thresholds     |
| **Response Goals**                 | Self-presentation strategy (appear stable, seek empathy, project competence)    |
| **Environment & Context**          | Socioeconomic background, life circumstances, adaptation to virtual interview   |

## Pipeline Architecture

The generation pipeline operates in three successive LLM stages:

```
┌─────────────────────────────────────────────────────────────┐
│                     Participant Profile                      │
│  (6 dimensions + PHQ-8 item-level scores)                   │
└──────────┬──────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│  Stage 1: Conversation Generation (LLM-1)                   │
│  ─ Acts as experienced psychotherapist                      │
│  ─ Generates 5 dialogues × ~10 turns each per participant   │
│  ─ Clinical symptoms expressed implicitly, not labeled      │
│  ─ Diverse topics across dialogues (work, relationships…)   │
└──────────┬──────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│  Stage 2: Automated Evaluation (LLM-2)                      │
│  ─ Acts as licensed clinical psychologist                   │
│  ─ Predicts PHQ-8 total score from 5 dialogues              │
│  ─ Validation: |predicted − target| < 3                     │
└──────────┬──────────────────────────────────────────────────┘
           │
      ┌────┴────┐
      ▼         ▼
   Pass?      Fail?
      │         │
      │         ▼
      │    ┌─────────────────────────────────────────┐
      │    │ Stage 3: Feedback & Regeneration         │
      │    │ ─ Structured feedback (scores + profile  │
      │    │   + LLM-2 evaluation) appended to prompt │
      │    │ ─ LLM-1 revises all 5 dialogues          │
      │    │ ─ Iterates up to 50× per participant     │
      │    └─────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│  Post-Processing (LLM-3)                                    │
│  ─ Standardizes format                                     │
│  ─ Saves profile + conversation set as patient simulator    │
└─────────────────────────────────────────────────────────────┘
```

## Dataset Statistics

| Severity          | PHQ-8 Range     | Participants  | Planned Dialogues | % of Total    |
| ----------------- | --------------- | ------------- | ---------------- | -------------- |
| None / Minimal    | 0–4            | 122           | 4,880            | 44.4%          |
| Mild              | 5–9            | 67            | 2,680            | 24.4%          |
| Moderate          | 10–14          | 43            | 1,720            | 15.6%          |
| Moderately Severe | 15–19          | 33            | 1,320            | 12.0%          |
| Severe            | 20–24          | 10            | 400              | 3.6%           |
| **Total**   | **0–24** | **275** | **11,000** | **100%** |

The planned dialogue counts assume five dialogues per participant per model with complete coverage. Higher-severity bands have fewer participants in this source cohort.

## Evaluated Models

| Model                     | Parameters | Active Params | Architecture            |
| ------------------------- | ---------- | ------------- | ----------------------- |
| **gpt-oss:120b**    | ~117B      | 5.1B          | Sparse MoE              |
| **gpt-oss:20b**     | ~21B       | 3.6B          | Sparse MoE              |
| **glm-4.7-flash**   | ~31B       | 3B            | Sparse MoE (bilingual)  |
| **deepseek-r1:14b** | 14B        | 14B           | Dense, Chain-of-Thought |
| **qwen3:4b**        | 4B         | 4B            | Dense                   |
| **qwen3.5:9b**      | 9B         | 9B            | Dense                   |
| **llama-3.1:8b**    | 8B         | 8B            | Dense                   |
| **gemma3:4b**       | 4B         | 4B            | Dense                   |

## Dataset and Access

**Public examples.** Each of the eight model directories in [`final_conversations_refined/`](final_conversations_refined/) contains `example001.txt` through `example005.txt`. Each file has five fictional conversations, with ten therapist–patient exchanges per conversation. Content differs across model directories, including files with the same name. The directory names illustrate the input layout; the examples were not produced by the named models or derived from E-DAIC records. They have no reference labels and must not be used to reproduce benchmark results.

**Full synthetic corpus (controlled access).** The corpus is kept separate from the Git repository. It contains 2,198 participant-level text files: 275 per model except `llama3.1:8b`, which has 273. A file may contain multiple dialogues. Access is subject to the original data-use terms, privacy review, approval, and acceptance of the applicable research data-use agreement.

<!-- Maintainer: replace the next line with a Markdown link to the approved access-request or agreement page, not a public download URL. -->
**Dataset access link:** Pending. During peer review, requests can be relayed through the journal. Approved users receive the download link after accepting the agreement.

### Install the authorized corpus

1. Download and extract the approved package **outside** the repository. It should contain a `final_conversations_refined/` directory with one subdirectory per model. The GitHub examples are not part of the download.
2. In a private working copy of the project, move the bundled examples aside, then copy the extracted corpus to the path used by the scripts. Run these commands from the project root, replacing `/path/to/extracted-package` with the local extraction path:

   ```bash
   test -d "/path/to/extracted-package/final_conversations_refined" &&
     test ! -e final_conversations_examples &&
     mv final_conversations_refined final_conversations_examples &&
     cp -R "/path/to/extracted-package/final_conversations_refined" .
   ```

   The resulting layout is `final_conversations_refined/<model>/Participant…-final-conversation_refined.txt`. Keep the downloaded data and participant-level outputs out of Git, including GitHub releases. Do not use a bulk upload that bypasses `.gitignore`.
3. With the required model available on Ollama, run `python evaluate_phq8.py --model qwen3:4b` to screen the extracted dialogues without regenerating or refining them. Use a fresh prediction output when switching from an example run to the corpus; the script skips participants already present in its CSV.

The corpus download does not include original E-DAIC interviews, participant profiles, or reference PHQ-8 annotations. Benchmark scoring requires separately authorized reference labels; generation requires separately authorized profiles. See [Setup](#setup) and [Ethics Statement](#ethics-statement).

## Repository Contents

| Stage                            | Script                                      | Output                                   |
| -------------------------------- | ------------------------------------------- | ---------------------------------------- |
| Generate and check conversations | `generate_final_conversations_all.py`     | `final_conversations/<model>/`         |
| Refine transcripts               | `refine_final_conversations.py`           | `final_conversations_refined/<model>/` |
| Predict PHQ-8 scores             | `evaluate_phq8.py`                        | `results/phq8_prediction_<model>.csv`  |
| Compare pairs                    | `1-judge.py`, `2-ranking-multimodel.py` | `results/comparison/`                  |
| Analyze Tasks 1-3                | `evaluate_*_multimodel.ipynb`             | `evaluation_results/`                  |

Prompt templates are in `llms-personas-initial-prompts/`, `depression_screening/`, and `evaluation/`. Model tags use `_` in place of `:` in output paths.

## Setup

Use Python 3.10+ and install the dependencies in the environment used for scripts and notebooks:

```bash
python -m pip install openai httpx 'pydantic>=2' pandas numpy scipy scikit-learn matplotlib seaborn jinja2 ipykernel nbformat
```

Place the authorized derived inputs next to this project:

```text
dataset/DAIC_WOZ_Depression_extension/
  participant_profiles/complete_profiles/
  participant_profiles/PHQ8_profiles/
  labels/Detailed_PHQ8_Labels_degree.csv
DepSimBench/
```

Generation requires the two profile directories. Notebook and ranking analyses require the detailed labels CSV; the derived inputs and profile-construction code are not included in this repository.

## Generate, Refine, and Screen

Run the stages from `DepSimBench/` with an Ollama server and the required models available. Use the same model tag for generation, refinement, and screening:

```bash
python generate_final_conversations_all.py --model qwen3:4b
python refine_final_conversations.py --model qwen3:4b --refiner qwen3:4b
python evaluate_phq8.py --model qwen3:4b
```

Run each command after the previous stage finishes. Set `--refiner` to the generation model to use the manuscript's same-model post-processing condition. `OLLAMA_HOST` defaults to `127.0.0.1:11434`. Generation accepts conversations when the judge's predicted PHQ-8 total differs from the target by less than 3 points. This is a model-based consistency filter, not independent clinical validation. Screening skips participants already present in its CSV; invalid new scores are not saved and can be retried. Check older CSVs for invalid values and inspect logs for failures.

### Slurm launchers

From the project root, run `mkdir -p slurm_log` before submitting any of the `run*.sh` scripts with `sbatch`. By default the job uses the Python and Ollama available on its `PATH`. If needed, set `CONDA_ENV` to your own environment and `CONDA_SH` to your local Conda initialization script if `conda` is not on `PATH`. The launchers request one GPU; use `sbatch` options to specify a GPU type, partition, or allocation account where required. Keep site settings out of version control and review job logs before sharing them.

## Pairwise Comparison

Prepare `final_conversations_refined_comparison/fold_1` through `fold_10` and `fold_1to10` using the intended participant membership. The scripts do not create folds. Transcript names must start with the participant identifier followed by `-`; the judge omits the first line of each file.

```bash
python 1-judge.py --folds {1..10} 1to10
python 2-ranking-multimodel.py --output results/pairwise_ranking_summary.csv
```

The full analysis requires all eleven folds and eight judges. Use `--fold-dir PATH` to select another fold directory or `--judger qwen3:4b` for a single judge. Existing comparison results are appended to and previously processed pairs are skipped; use fresh outputs for a different cohort. Equal-reference-score pairs are excluded from ranking accuracy, and ties on unequal-score pairs count as errors.

## Notebook Examples

Run the notebooks from the project root with the authorized labels CSV and the eight `results/phq8_prediction_<model>.csv` files. Screening produces one prediction CSV per model; existing predictions may also be placed in `results/`. Edit the notebook model lists and paths for a different set of predictions.

| Task                     | Notebook                                 | Manuscript outputs                                 |
| ------------------------ | ---------------------------------------- | -------------------------------------------------- |
| Binary detection         | `evaluate_depressed_multimodel.ipynb`  | Shared-cohort classification and confusion tables (Tables 3–4), plus separate historical figures |
| Total-score and severity | `evaluate_severity_multimodel.ipynb`   | Score and severity-band figures                    |
| Item-level scoring       | `evaluate_item_level_multimodel.ipynb` | Item accuracy, MAE, kappa, bias, and radar figures |

**Task 1: reproducing revised manuscript Tables 3 and 4**

With authorized access to the original study's saved predictions and reference labels, run the binary notebook through **Save shared-cohort tables**; no fresh inference or significance tests are needed. The notebook requires all eight prediction files and reports usable coverage per model and exclusions from the shared cohort. It compares the returned binary labels with the recorded reference labels, not labels derived from a PHQ-8 total threshold. The study inputs yield 270 shared cases (204 negatives and 66 positives); new inference can yield different predictions or coverage.

The notebook exports `evaluation_results/multimodel_binary_summary.csv` (Table 3) and `evaluation_results/multimodel_binary_confusion.csv` (Table 4). Balanced accuracy is the mean of the two class recalls. For example, on the study cohort, gpt-oss:120b has accuracy **0.8519** and balanced accuracy **0.8661**; gpt-oss:20b has accuracy **0.8481** and balanced accuracy **0.8790**. The three historical figures intentionally use model-specific cohorts, as in the manuscript, and do not supply either table.

**Example: item-level radar figure**

![Item-level radar plots from the manuscript](figs/item_radar.png)

The left panel shows an MAE-based score (`1 - MAE/3`), not exact-match accuracy; the right panel shows quadratic weighted kappa. The item-level notebook recreates this figure from prediction CSVs.

After running all three notebooks, run `python finalize_significance.py` to apply the joint Holm correction to the primary Task 1-3 comparisons. The package does not include the manuscript's profile construction, quality audit, original-interview and fixed-corpus baselines, or generation-cost analyses.

## Ethics Statement

DepSimBench is a secondary-data study using E-DAIC interview transcripts and PHQ-8 annotations under a research data-use agreement. No new participants were recruited. The source studies report their own consent and ethics procedures; those procedures do not by themselves establish approval or exemption for this secondary study or permission to redistribute derived materials. The project does not redistribute original interviews or PHQ-8 annotations.

Source-grounded synthetic dialogues are intended to protect participant anonymity. As a precaution, review derived materials for any unintended sensitive or identifying details before any authorized sharing. Use the controlled corpus only for approved research under the applicable agreement. Keep it and participant-level outputs in authorized storage, do not attempt to identify participants, and do not redistribute derived data without express permission. The public examples contain no participant data.

**Research use only.** DepSimBench is not a clinical diagnostic or screening tool and must not be used to make clinical or crisis-risk decisions about individuals. 

The repository's code license does not grant rights to the controlled corpus or to E-DAIC data.

## Citation

```
@article{depsim2025,
  title={DepSimBench: Scaling Data-Grounded Patient Simulation and Multi-Task Benchmarking for Depression Assessment via LLMs},
  author={...},
  journal={...},
  year={2026}
}
```

## License

MIT

## Acknowledgments

- [E-DAIC](https://dcapswoz.ict.usc.edu/) dataset from the USC Institute for Creative Technologies
- [Ollama](https://ollama.ai/) for model serving infrastructure
