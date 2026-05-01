# Submission Candidates Guide

This folder stores all Kaggle upload candidate files.

## Folder structure

- `submitted_frozen/`: already submitted to Kaggle (immutable filename set).
- `day5_queue/`: current planned submission candidates.
- `archive_experiments/`: older or exploratory candidates kept for reference.

## 1) Frozen filenames (must not rename)

The following files have already been submitted to Kaggle and are treated as immutable identifiers (stored under `submitted_frozen/`):

- `submitted_frozen/candidate_day3_roberta70_deberta30_softvote.csv`
- `submitted_frozen/candidate_day3_roberta80_deberta20_softvote.csv`  *(Day4 probe A; filename kept for Kaggle history consistency)*
- `submitted_frozen/candidate_day3_roberta_seed42_plus_deberta_base_seed42_softvote.csv`
- `submitted_frozen/candidate_day4_upside_roberta_deberta_oof_stacking_v1.csv`
- `submitted_frozen/candidate_day5_formal_3way_stacking_elron_kfold.csv`
- `submitted_frozen/candidate_day5_formal_softvote_r50_d20_e30.csv`
- `submitted_frozen/candidate_final_3way_stacking_c03_elron_kfold.csv`
- `submitted_frozen/candidate_final_softvote_r05_d45_e50_oofopt.csv`
- `submitted_frozen/candidate_kf5_seed4244_softvote_r04_fix.csv`
- `submitted_frozen/candidate_kf5_seed42_r04_fix.csv`
- `submitted_frozen/candidate_kf5_seed42454445_softvote_r04.csv`
- `submitted_frozen/candidate_kf5_seed45_r04.csv`
- `submitted_frozen/candidate_02_R03.csv`
- `submitted_frozen/candidate_01_R04.csv`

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

1. Keep historical submitted files unchanged in `submitted_frozen/`.
2. Put immediate next-day candidates in the active day queue, such as `day5_queue/`.
3. Keep older exploratory candidates in `archive_experiments/`.
4. Generate new files using the new naming rule.
5. Record each new file in planning logs with:
   - date
   - role (`safe`/`upside`)
   - source probabilities/models
   - public score
   - delta vs anchor
