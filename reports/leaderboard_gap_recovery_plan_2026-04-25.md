# Leaderboard Gap Recovery Plan (2026-04-25)

Update note (same day): Day 1 submission quota has been used. Plan below is revised to start from Day 2 with corrected ensemble pipeline and score-threshold decision gates.

Update note (2026-04-26): `candidate_kf5_seed42_r04_fix.csv` scored 0.74710 on public LB, which is below both `candidate_01_R04` (0.75647) and `candidate_kf5_seed45_r04` (0.75316). The K-fold seed42 safe-track is therefore downgraded from anchor status.

## 1) Current Situation Snapshot

- Competition remaining time: 7 days.
- Current best public score: 0.75647.
- Top leaderboard score: 0.83443.
- Gap to rank-1: about 0.078.
- Existing pipeline status:
  - Sparse models (TF-IDF + linear) have plateaued around high 0.68 CV.
  - RoBERTa is the winning family in local experiments.
  - Previous RoBERTa strategy mostly relied on a single 80/20 split, which is high-variance on small training size.
  - Day2 corrected seed42 K-fold candidate (`candidate_kf5_seed42_r04_fix.csv`) scored 0.74710 and underperformed anchor.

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
- Control goal: prioritize public-LB-proven anchor candidates and stop extending tracks that repeatedly lose to anchor.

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
- scripts/roberta_kfold_ensemble_v2.py

Recommended baseline command (R04-like profile + K-fold):

```bash
python scripts/roberta_kfold_ensemble_v2.py \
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
  --test-prob-output reports/test_prob_seed42_r04.csv \
  --oof-output reports/roberta_kfold_oof_seed42_r04.csv \
  --report-output reports/roberta_kfold_report_seed42_r04.md
```

Recommended multi-seed command variants:
- seed=43, output suffix seed43
- seed=44, output suffix seed44

Correct soft-vote command (must use test probability files, not OOF):

```bash
python scripts/generate_softvote_ensemble.py \
  --inputs reports/test_prob_seed42_r04.csv reports/test_prob_seed43_r04.csv reports/test_prob_seed44_r04.csv \
  --output submission_candidates/candidate_kf5_seed424344_softvote_r04.csv
```

Guardrail:
- Any ensemble run is invalid if inputs do not contain `row_id`, `prob_0`, `prob_1`.
- Any ensemble run is invalid if row_id alignment produces missing probabilities.

## 6) Revised 7-Day Focused Schedule

**Strategy shift: Day 1 consumed. Continue from Day 2 with pipeline correction + controlled submissions.**

### Day 1 (Completed, no remaining quota)

Observed outcomes:
1. `candidate_kf5_seed45_r04.csv` public = 0.75316.
2. `candidate_kf5_seed42454445_softvote_r04.csv` public = 0.50247.
3. Root issue confirmed: old ensemble path incorrectly merged test row_id with train OOF probabilities.

Historical incident label:
- `candidate_kf5_seed42454445_softvote_r04.csv` is an **invalid historical artifact**.
- It must never be used as evidence against soft-vote strategy quality.

Action taken:
1. Ensemble script corrected to require test probability files (`prob_0`, `prob_1`).
2. K-fold v2 script now supports `--test-prob-output` for valid test-time ensembling.

### Day 2: Recovery Day (No Submission if Quota Reset Not Available)

Primary tasks:
1. Reproduce two reference seeds (42, 44) using `roberta_kfold_ensemble_v2.py` with `--test-prob-output`.
2. Generate corrected 2-seed/3-seed soft-vote files from test probabilities only.
3. Run sanity checks:
   - row count = 11,000
   - label ratio is not collapsed (class 0 or 1 should not exceed 85% without reason)
   - per-file row_id fully aligned, no NaN in probs

Output targets:
- reports/test_prob_seed42_r04.csv
- reports/test_prob_seed44_r04.csv
- submission_candidates/candidate_kf5_seed4244_softvote_r04_fix.csv

Executed Day2 result:
1. Submitted safe candidate: `candidate_kf5_seed42_r04_fix.csv`
2. Public score: 0.74710 (failed against anchor 0.75647 by -0.00937)
3. Decision: seed42 K-fold path is not eligible as safe candidate.

Decision rule (required after Day 2 public feedback):
- If `soft-vote >= safe + 0.0010`: treat soft-vote as new primary upside path, expand to 3-seed/5-seed ensemble.
- If `|soft-vote - safe| < 0.0010`: keep both candidates in pool; do not conclude superiority yet.
- If `soft-vote <= safe - 0.0020`: pause ensemble expansion and return to single-model robust variants.
- If a new track loses to anchor by more than `0.0040` for 2 validations, stop that track and reallocate quota to orthogonal candidates.

### Day 3: Add Diversity Carefully

Tasks:
1. Add seed 43 test-prob output.
2. Build corrected 3-seed soft-vote (42, 43, 44).
3. Compare against best single-seed submission.

Submission plan (if quota available):
1. Safe: `candidate_01_R04.csv` (current best public anchor).
2. Upside: **must be selected by threshold rule and should be orthogonal to failed seed42 path**.


### Day 4: Localized Single-Factor Tuning

Execute only if corrected ensemble is stable (not random-like and no integrity errors).

Tasks (one factor per run, keep all else fixed):
1. Test learning_rate in [1.5e-5, 1.75e-5, 2.25e-5, 2.5e-5], best seed + ES.
2. Test max_len in [96, 112, 128, 144, 160], best config from LR.

Generate 1-2 new candidates. Submit best.

### Day 5: Freeze Candidate Pool

Tasks:
1. Stop new experimentation.
2. Lock best 3:
   - Anchor: best single-seed (either raw or ES).
   - Ensemble: best multi-seed soft-vote.
   - Tuning: best single-factor variant (if >0.003 improvement).
3. Reproduce each locked candidate once to confirm stability.

Submission plan:
1. Anchor + ensemble, or
2. Anchor + best tuning variant.

### Day 6-7: Conservative Finish

Tasks:
1. No new experiments.
2. Submit locked candidates only.
3. Day 6: Anchor + Ensemble.
4. Day 7: Anchor + best alternate (if public hasn't regressed).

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

Additional required fields:
- `safe_vs_upside_delta` (public score difference)
- `trigger_rule_applied` (improve / tie-band / regress)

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

1. Keep `candidate_01_R04.csv` as safe anchor until a candidate beats it on public LB.
2. Prioritize one orthogonal upside candidate (not seed42-like K-fold single-seed) for next quota.
3. Record integrity checks and delta-to-anchor for every new submission.
4. Enforce threshold gate; do not extend tracks that violate stop-loss rule.
