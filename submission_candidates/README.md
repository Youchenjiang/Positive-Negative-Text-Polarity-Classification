# Submission Candidates Guide

This folder stores all Kaggle upload candidate files.

## 1) Frozen filenames (must not rename)

The following files have already been submitted to Kaggle and are treated as immutable identifiers:

- `candidate_day3_roberta70_deberta30_softvote.csv`
- `candidate_day3_roberta_seed42_plus_deberta_base_seed42_softvote.csv`
- `candidate_kf5_seed4244_softvote_r04_fix.csv`
- `candidate_kf5_seed42_r04_fix.csv`
- `candidate_kf5_seed42454445_softvote_r04.csv`
- `candidate_kf5_seed45_r04.csv`
- `candidate_02_R03.csv`
- `candidate_01_R04.csv`

Rule:
- Do not rename, overwrite, or delete frozen files.
- If a regenerated file is needed, create a new filename.

## 2) Naming rule for NEW files only

Use this format for all newly generated candidates:

`candidate_day<d>_<role>_<family_or_blend>_<recipe>.csv`

Examples:
- `candidate_day4_safe_roberta_r04_anchor.csv`
- `candidate_day4_upside_roberta80_deberta20_softvote.csv`
- `candidate_day5_upside_roberta_seed42_seed44_softvote.csv`

## 3) Recommended workflow

1. Keep historical submitted files unchanged.
2. Generate new files using the new naming rule.
3. Record each new file in planning logs with:
   - date
   - role (`safe`/`upside`)
   - source probabilities/models
   - public score
   - delta vs anchor
