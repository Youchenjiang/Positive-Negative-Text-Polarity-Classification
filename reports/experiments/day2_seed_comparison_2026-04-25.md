# Day 2 Seed Comparison (2026-04-25)

## 1) Scope

- Model family: RoBERTa K-fold pipeline.
- Shared config: lr=2e-5, epochs=3.0, bs=16, max_len=128, wd=0.01, warmup_steps=150.
- Variable factor: random seed only.

## 2) Fold Results

### Seed 42

- Fold 1: acc=0.8175, f1=0.8274
- Fold 2: acc=0.8125, f1=0.8120
- Fold 3: acc=0.8175, f1=0.8104
- Fold 4: acc=0.8250, f1=0.8309
- Fold 5: acc=0.8550, f1=0.8585
- OOF accuracy: 0.8255
- OOF f1: 0.8282

### Seed 43

- Fold 1: acc=0.8450, f1=0.8426
- Fold 2: acc=0.8525, f1=0.8543
- Fold 3: acc=0.7900, f1=0.7835
- Fold 4: acc=0.8350, f1=0.8316
- Fold 5: acc=0.8150, f1=0.8195
- OOF accuracy: 0.8275
- OOF f1: 0.8265

### Seed 44

- Fold 1: acc=0.8025, f1=0.8010
- Fold 2: acc=0.8375, f1=0.8434
- Fold 3: acc=0.8375, f1=0.8418
- Fold 4: acc=0.8375, f1=0.8463
- Fold 5: acc=0.8475, f1=0.8479
- OOF accuracy: 0.8325
- OOF f1: 0.8363

## 3) Ranking By OOF Accuracy

1. Seed 44: 0.8325
2. Seed 43: 0.8275
3. Seed 42: 0.8255

## 4) Candidate Outputs

- submission_candidates/candidate_kf5_seed42_r04.csv
- submission_candidates/candidate_kf5_seed43_r04.csv
- submission_candidates/candidate_kf5_seed44_r04.csv
- submission_candidates/candidate_kf5_seed424344_hardvote_r04.csv

## 5) Day 2 Submission Recommendation

1. Safe candidate: seed 44 single model candidate.
2. Upside candidate: 3-seed hard-vote ensemble candidate.

## 6) Notes

- Seed variance is meaningful; single-seed reliance is risky.
- Next improvement step should prioritize probability-level multi-seed soft voting.
