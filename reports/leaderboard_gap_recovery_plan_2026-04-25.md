# Leaderboard Gap Recovery Plan (2026-04-25)

## 1) Current Situation Snapshot

- Competition remaining time: 7 days.
- Current best public score: 0.75647.
- Top leaderboard score: 0.83443.
- Gap to rank-1: about 0.078.
- Existing pipeline status:
  - Sparse models (TF-IDF + linear) have plateaued around high 0.68 CV.
  - RoBERTa is the winning family in local experiments.
  - Previous RoBERTa strategy mostly relied on a single 80/20 split, which is high-variance on small training size.

## 2) Core Diagnosis (What Was Missing)

1. Validation design gap:
Single split was used for major decisions; this can overfit split-specific patterns and produce unstable leaderboard behavior.

2. Robustness gap:
No standard K-fold OOF process was used as the main candidate generator.

3. Submission governance gap:
There was a candidate strategy, but no strict day-by-day decision protocol with stop conditions.

4. Data shift handling gap:
Train/test distribution is not identical; therefore, relying on one split or one seed is risky.

## 3) Goal For The Remaining 7 Days

- Primary goal: maximize final private score, not public short-term fluctuation.
- Operational goal: always keep one safe candidate and one upside candidate per day.
- Process goal: all model decisions must be based on K-fold OOF evidence and diversity evidence.

## 4) Non-Negotiable Rules

1. No more broad sparse-feature exploration unless a clear new hypothesis appears.
2. Every new transformer candidate must come from K-fold or multi-seed evidence.
3. Daily 2 submissions policy:
   - Submission A: safe (highest robust local evidence).
   - Submission B: upside (high diversity, controlled local drop).
4. Never submit two near-identical candidates on the same day.
5. Keep all logs (config, local score, public score, decision reason) on the same day.

## 5) Execution Pipeline (Technical Standard)

Main script for robust candidate generation:
- scripts/roberta_kfold_ensemble.py

Recommended baseline command (R04-like profile + K-fold):

```bash
python scripts/roberta_kfold_ensemble.py \
  --model-name roberta-base \
  --n-splits 5 \
  --seed 42 \
  --learning-rate 2e-5 \
  --epochs 3.0 \
  --batch-size 16 \
  --grad-accum 1 \
  --max-len 128 \
  --weight-decay 0.01 \
  --warmup-steps 150 \
  --label-smoothing 0.0 \
  --submission-output submission_candidates/candidate_kf5_seed42_r04.csv \
  --oof-output reports/roberta_kfold_oof_seed42_r04.csv \
  --report-output reports/roberta_kfold_report_seed42_r04.md
```

Recommended multi-seed command variants:
- seed=43, output suffix seed43
- seed=44, output suffix seed44

If resources allow, run 3 seeds and ensemble their test probabilities externally.

## 6) 7-Day Detailed Schedule

### Day 1: Establish Robust Baseline

Tasks:
1. Run K-fold baseline with seed 42 using the command above.
2. Verify OOF metrics and fold stability from report.
3. Generate first safe submission candidate.

Expected outputs:
- submission_candidates/candidate_kf5_seed42_r04.csv
- reports/roberta_kfold_oof_seed42_r04.csv
- reports/roberta_kfold_report_seed42_r04.md

Submission plan:
1. Submit safe candidate first.
2. If second slot remains, submit existing diverse backup (for example old R03 candidate).

### Day 2: Seed Robustness Expansion

Tasks:
1. Run same config with seed 43 and seed 44.
2. Compare OOF performance and fold variance across seeds.
3. Build a seed ensemble candidate (soft vote across seed-level predictions).

Expected outputs:
- candidate_kf5_seed43_r04.csv
- candidate_kf5_seed44_r04.csv
- candidate_seed_ensemble_r04.csv

Submission plan:
1. Safe: best single-seed K-fold candidate.
2. Upside: seed ensemble candidate.

### Day 3: Local Neighborhood Around R04

Tasks (small controlled search only):
1. Keep all fixed, change only learning rate around [1.5e-5, 2.5e-5].
2. Keep all fixed, compare max_len 128 vs 160.
3. Keep all fixed, compare epochs 2.5 vs 3.0.

Design rule:
- One-factor-at-a-time. No multi-factor random search.

Submission plan:
1. Safe: best Day 1/2 robust anchor.
2. Upside: best single-factor improved candidate.

### Day 4: Diversity Candidate Day

Tasks:
1. Build one deliberately different candidate (for example R03-like higher LR but still K-fold).
2. Compute disagreement ratio against safe anchor predictions.
3. Keep upside only if disagreement is meaningful and OOF drop is controlled.

Acceptance rule for upside:
- OOF drop <= 0.01 vs safe anchor.
- Prediction disagreement high enough to justify exploration.

### Day 5: Hard-Case Review Day

Tasks:
1. Use OOF file to inspect errors on negation/contrast style samples.
2. Validate whether candidate improvements come from hard-case wins or random fluctuation.
3. Remove candidates that only improve easy samples.

Output:
- A short note in report describing which error buckets changed.

### Day 6: Lock Final Candidate Pool

Tasks:
1. Freeze top 3 candidates:
   - Safe anchor
   - Best seed ensemble
   - Best diversity candidate
2. Reproduce each candidate once to confirm reproducibility.
3. Ensure all files are named clearly and stored under submission_candidates.

Submission plan:
1. Safe first.
2. Best alternate second.

### Day 7: Final Submission Governance

Tasks:
1. Do not open new research direction.
2. Submit only from frozen pool.
3. Use remaining slots for the best two candidates based on cumulative evidence.

Decision priority:
1. Reproducibility
2. OOF robustness
3. Public score history
4. Diversity as tie-breaker

## 7) Candidate Naming Convention

Use this format to avoid confusion:

candidate_<type>_kf<n>_seed<seed>_lr<lr>_ep<epochs>_len<maxlen>.csv

Example:
- candidate_safe_kf5_seed42_lr2e-5_ep3.0_len128.csv
- candidate_upside_kf5_seed43_lr3e-5_ep2.0_len128.csv

## 8) Daily Tracking Template (Must Fill)

Create one daily section in a running log file.

Template:

```text
Date:
Candidate ID:
Config:
OOF Accuracy:
OOF F1:
Fold variance notes:
Public LB score:
Role (safe/upside):
Why submitted:
What changed vs yesterday:
Decision for tomorrow:
```

## 9) Risk Controls

1. Overfitting public leaderboard:
Countermeasure: always prioritize OOF stability and reproducibility.

2. Last-minute panic experiments:
Countermeasure: Day 6 onward no new direction allowed.

3. Resource shortage:
Countermeasure: reduce to 3-fold for exploration, then reconfirm best on 5-fold.

4. Mis-tracking files:
Countermeasure: strict naming convention and daily log update.

## 10) Stop Conditions (When To Stop Tuning)

Stop searching and lock pool if any condition is true:

1. No OOF improvement >= 0.003 for 2 consecutive days.
2. New candidates only trade tiny public noise with no reproducible local gain.
3. Safe anchor remains dominant under repeated reruns.

## 11) Immediate Next 3 Actions

1. Run Day 1 K-fold baseline command now.
2. Record outputs and first safe candidate in daily log.
3. Prepare Day 2 seed 43 and seed 44 runs.
