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

## 6) Revised 7-Day Focused Schedule

**Strategy shift: Converge immediately on two highest-ROI submission targets.**

### Day 1 (TODAY): Deploy Dual Proof-of-Concept

**Rationale:** Establish two anchors to measure OOF↔Public correlation and ensemble benefit before deep tuning.

Tasks:
1. Rerun seed 44 with new early-stopping enabled (patience=1, eval_strategy="epoch").
2. Generate probability-level 4-seed soft-vote ensemble (seeds 42, 43, 44, 45).
3. Prepare both for same-day submission.

Expected outputs:
- submission_candidates/candidate_kf5_seed44_es_r04.csv (Safe)
- submission_candidates/candidate_kf5_seed424345_softvote_es_r04.csv (Upside)
- reports/day1_early_stopping_comparison.md

Submission plan:
1. Safe: seed44 + early stopping (direct validation of early-stopping benefit).
2. Upside: 4-seed soft-vote ensemble (direct validation of ensemble ceiling).

Critical decision signal:
- If safe OOF jumps 0.002+: early stopping is valuable, pursue it Day 2+.
- If upside OOF >> safe: ensemble is the growth path, expand seed count Days 2-3.
- If both flat: signal data distribution mismatch, pivot to conservative holdout Day 2+.

### Day 2: Decision Protocol Based on Day 1 Public Feedback

**Conditional flows:**

**Path A (Early Stopping Wins):**
- Tasks: Expand early-stopping to seeds 43, 46, 47 (3 more seeds).
- Build 4-seed ES soft-vote.
- Submit best single ES model + ES ensemble.

**Path B (Ensemble Wins):**
- Tasks: Confirm 4-seed soft-vote was not noisy; expand to 6-seed soft-vote (add seeds 46, 47).
- Confirm fold stability across extended seed range.
- Submit best raw single seed (seed44) + 6-seed soft-vote.

**Path C (Conservative Holdout):**
- If Day 1 public scores are flat or regress:
  - Run robust reproducibility check: rerun seed 44 three times, verify < 0.002 variance.
  - If reproducible, keep seed44 as frozen anchor.
  - Do not add new experimental variants; save budget for Day 4+.


### Day 3: Localized Single-Factor Tuning (If Path A/B, skip if Path C)

**Execute only if Day 1-2 public momentum is positive (public score > 0.765).**

Tasks (one factor per run, keep all else fixed):
1. Test learning_rate in [1.5e-5, 1.75e-5, 2.25e-5, 2.5e-5], best seed + ES.
2. Test max_len in [96, 112, 128, 144, 160], best config from LR.

Generate 1-2 new candidates. Submit best.

### Day 4: Freeze Candidate Pool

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

### Day 5-7: Conservative Finish

Tasks:
1. No new experiments.
2. Submit locked candidates only.
3. Day 5: Anchor + Ensemble.
4. Day 6: Anchor + best alternate (if public hasn't regressed).
5. Day 7: Use final 2 slots on best historical pairing based on cumulative public scores.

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
