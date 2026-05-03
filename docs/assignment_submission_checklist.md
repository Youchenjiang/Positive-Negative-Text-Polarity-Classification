# Assignment Submission Checklist

This checklist translates the Kaggle experiment repository into the files needed
for the ee-class submission.

## Required Files

The assignment requires:

1. Kaggle CSV submission file
2. Python implementation files or a Colab link with viewing permission
3. a document of up to 10 pages describing the experimental procedure

Required naming format:

```text
<studentID>_<name>_kaggle2.csv
<studentID>_<name>_kaggle2.docx
```

Actual file names for this submission:

```text
114423046_蔣侑宸_kaggle2.csv
114423046_蔣侑宸_kaggle2.docx
```

## Final CSV Source

Use the best final private-score submission as the CSV source:

```text
submission_candidates/submitted_frozen/candidate_day5_formal_3way_stacking_elron_kfold.csv
```

Final leaderboard scores:

| Submission | Public | Private | Role |
|---|---:|---:|---|
| `candidate_day5_formal_3way_stacking_elron_kfold.csv` | `0.78925` | `0.79796` | final best |
| `candidate_final_softvote_r05_d45_e50_oofopt.csv` | `0.78760` | `0.79769` | selected hedge |

Displayed final rank:

```text
20
```

Before upload, validate the source artifacts:

```bash
python scripts/utils/validate_reproduction_artifacts.py
```

## Code Submission Scope

Submit or reference the repository code needed to reproduce the final path:

```text
requirements.txt
docs/reproducibility_workflow.md
scripts/train/baseline.py
scripts/train/baseline_tuning.py
scripts/train/baseline_context_experiments.py
scripts/train/baseline_error_driven_experiments.py
scripts/train/roberta_kfold_ensemble_v2.py
scripts/train/third_model_kfold_finetune.py
scripts/ensemble/train_stacking_meta.py
scripts/ensemble/generate_softvote_ensemble.py
scripts/utils/validate_reproduction_artifacts.py
```

Optional supporting scripts:

```text
scripts/utils/eda.py
scripts/train/model_family_benchmark.py
scripts/ensemble/generate_hf_sentiment_submission.py
scripts/ensemble/calibrate_and_blend.py
```

## Report Backbone

Use `reports/experiments/assignment_report_final_en.md` as the English report
source. It is based on `docs/reproducibility_workflow.md` and can cite detailed
results from:

```text
reports/experiments/assignment_report_final_en.md
reports/experiments/assignment_report_working_notes.md
reports/experiments/baseline_report.md
reports/experiments/baseline_context_experiments_report.md
reports/experiments/roberta_kfold_report_seed42_r04_fix.md
reports/experiments/deberta_base_kfold_report_seed42.md
reports/experiments/day5_elron_deberta_v3_large_sent_kfold_report.md
reports/experiments/day5_formal_3way_stacking_elron_kfold_report.md
reports/experiments/final_3way_stacking_c03_elron_kfold_report.md
```

## Suggested 10-page Report Structure

1. Task and data description
2. Reproducible environment and repository layout
3. Baseline methods
4. Transformer K-fold training protocol
5. Three model branches
6. OOF stacking and soft-vote ensembling
7. Leaderboard results
8. Final selected submission and conclusion

## Final Consistency Checks

Run these checks before creating the final `.docx`:

1. `python scripts/utils/validate_reproduction_artifacts.py`
2. confirm the CSV copied for ee-class is from the best private-score file
3. confirm the CSV has exactly `row_id,LABEL`
4. confirm the CSV row count is `11000`
5. confirm the document names the final private score as `0.79796`
6. confirm the document says the final score came from the Day5 formal three-model stacking candidate
