# Day 1 Leaderboard Analysis: Critical Findings
**Date**: 2026-04-25  
**Status**: Public/Private Split Aware Diagnostic (33% public, 67% private)

---

## Submission Results Summary

### Public Leaderboard Scores

| Submission | Method | OOF | Public | Gap | Status |
|-----------|--------|-----|--------|-----|--------|
| candidate_01_R04.csv | Previous baseline (2d ago) | N/A | **0.75647** | — | **BEST (reference)** |
| candidate_02_R03.csv | Previous tuning (2d ago) | N/A | 0.75206 | -0.00441 | — |
| **candidate_kf5_seed45_r04.csv** | **K-fold seed45** | **0.8355** | **0.75316** | **-0.08234** | **New seed, lower than best** |
| **candidate_kf5_seed42454445_softvote_r04.csv** | **4-seed soft-vote** | ~0.8300* | **0.50247** | **Failure** | **CRITICAL ISSUE** |

*Estimated 4-seed ensemble OOF from average of constituent seeds (0.8255, 0.8275, 0.8325, 0.8355)

---

## Rule-Aware Interpretation (Kaggle 33% Public / 67% Private)

Competition rule reminder:

"This leaderboard is calculated with approximately 33% of the test data. The final results will be based on the other 67%, so the final standings may be different."

Implications for interpretation:
- A single public score is noisy and should not be treated as final truth.
- OOF vs public gaps can happen on small datasets and partial-test leaderboard settings.
- Strategy decisions should use trend across multiple submissions, not one score alone.
- However, extremely anomalous outputs (e.g., near-random 0.50) still require implementation-level debugging.

---

## Critical Issues Identified

### 🔴 Issue 1: Massive OOF↔Public Divergence (Seed 45)
**Observation**: 
- OOF accuracy: 0.8355 (excellent on validation folds)
- Public score: 0.75316 (9% lower than OOF)
- Gap magnitude: 0.08234 (large; may be amplified by 33% public sampling noise)

**Root Cause Hypotheses**:
1. **Distribution shift**: Test set (public) differs fundamentally from training distribution
   - Different label balance (e.g., public is 60% negative vs train 50/50)
   - Different text patterns, length distribution, vocabulary
   - OOF measures on stratified train/val split, not on true test domain

2. **K-fold leakage or overfitting**: Possible data leakage between folds
   - Less likely: stratified k-fold with explicit random_state should prevent this
   - But: OOF may overestimate if folds not truly independent

3. **Model artifact mismatch**: 
   - Training on RoBERTa-base with fixed config (3 epochs, LR 2e-5)
   - Test set may reward different patterns (e.g., longer sequences, rare words)
   - OOF folds may not capture this divergence

4. **Submission format/encoding error** (less likely):
   - CSV structure correct (11,001 rows, row_id + LABEL)
   - But: possible label encoding mismatch (0/1 vs class names)

**Impact (revised)**: 
- Current evidence suggests OOF has weak short-term correlation with public for this run.
- This does **not** prove K-fold is universally invalid; it means we need additional submissions and private-LB-aware risk control.

---

### 🔴 Issue 2: Soft-Vote Ensemble Catastrophic Failure (Score 0.50247)
**Observation**:
- 4-seed soft-vote score: 0.50247 (50% accuracy, random-like performance)
- Expected: ~0.8360 based on constituent seeds' OOF scores

**Root Cause Analysis**:
1. **Incorrect data join target (confirmed by checklist)**:
   - `generate_softvote_ensemble.py` uses test `row_id` as base, then left-joins train OOF probabilities by `row_id`.
   - Simulated merge result: only 2,000/11,000 rows overlap; 9,000/11,000 rows have missing probabilities.
   - Missing-rate in probability columns: 81.8182%.

2. **Prediction distribution collapse (confirmed by checklist)**:
   - Soft-vote label distribution: class 0 = 90.7364%, class 1 = 9.2636%.
   - Seed45 label distribution: class 0 = 48.4455%, class 1 = 51.5545%.
   - Soft-vote vs seed45 agreement is only 48.58%, indicating unstable/invalid ensemble behavior.

3. **Missing true test-probability ensemble pipeline**:
   - Script averages joined OOF probabilities, not independently generated per-seed test probabilities from consistent pipelines.
   - True soft-vote should aggregate test-time probabilities from valid per-seed inference outputs.

**Impact**: 
- The submitted soft-vote file is technically unreliable due to join/probability integrity issues.
- The fix priority is implementation correction first, then leaderboard re-evaluation.

---

### 🔴 Issue 3: K-Fold Strategy Underperformed vs. Single Baseline (Seed 45 vs. R04)
**Observation**:
- Seed45 public: 0.75316
- Previous baseline (candidate_01_R04.csv, 2d ago): 0.75647
- Delta: -0.00331 (seed45 is worse)

**Possible Causes**:
1. **Random variation**: Single seed ≠ ensemble, higher variance expected
2. **Hyperparameter mismatch**: R04 may use different LR, epochs, or other params
3. **Different model initialization**: Same architecture, different random initialization → different test performance
4. **Data contamination**: R04 may have used slightly different train/test split

**Impact**: 
- K-fold OOF > baseline OOF, but public performance ≤ baseline public
- OOF is **misleading metric** for this problem

---

## Diagnosis: Why OOF Failed as Proxy

### Fundamental Problem (Reframed)
The combined effect of (a) 33% public sampling noise and (b) possible domain shift can decouple OOF from public in short windows:

- **OOF evaluation**: Stratified K-fold on same 2000 samples
  - Measures generalization within same distribution
  - Assumes test follows same distribution as training
  
- **Public test**: Likely from different source or collection period
  - Different label balance, text style, or difficulty
  - Violates i.i.d. assumption

### Evidence
- OOF scores 0.83+ (very high)
- Public scores ~0.756 (competitive but lower)
- Soft-vote 0.502 with 81.8% merged-probability missing-rate (suggests pipeline bug)

---

## Executed Soft-Vote Technical Checklist

Checklist scope: format integrity, row alignment, label distribution, merge validity.

| Check Item | Result | Interpretation |
|---|---:|---|
| `seed45` rows | 11,000 | Valid submission size |
| `softvote` rows | 11,000 | Valid submission size |
| `seed45` vs `softvote` row_id identical | Yes | File shape alignment is fine |
| `seed45` label distribution | 0: 48.45%, 1: 51.55% | Balanced prediction |
| `softvote` label distribution | 0: 90.74%, 1: 9.26% | Collapsed/biased output |
| `softvote` vs `seed45` agreement | 48.58% | Ensemble behavior inconsistent |
| Simulated merge overlap (`test row_id` join `OOF row_id`) | 2,000 / 11,000 | Limited overlap |
| Simulated merge NaN rate (`oof_prob_0/1`) | 81.8182% | Critical probability loss |

Checklist conclusion:
- Confirmed major implementation flaw in soft-vote generation path.
- This specific 0.502 result should be treated as a faulty submission outcome, not as evidence that ensembling is inherently bad.

---

## Implications for Day 2+ Strategy

### ❌ Invalidated / Suspended (Current Evidence)
1. **Current soft-vote implementation** — Broken, must fix before any ensemble conclusion.
2. **Single-submission OOF→public inference** — Insufficient evidence under 33/67 rule.
3. **Immediate scaling to more seeds without pipeline fix** — High risk of wasting submission budget.

### ✅ Revised Path Forward

#### Path A: Investigate R04 Baseline Success
- **Action**: Reverse-engineer `candidate_01_R04.csv` training
  - What hyperparameters (LR, epochs, batch size)?
  - Single seed or ensemble?
  - Validation metric used?
- **Goal**: Reproduce R04's 0.75647 public score, then iterate on it
- **Timeline**: 2–3 hours

#### Path B: Domain Adaptation Diagnostics
- **Action**: Analyze prediction errors on OOF vs test if possible
  - Which text patterns does seed45 mispredict on OOF?
  - Are those patterns common in public test?
  - Test data augmentation / fine-tuning on diverse data
- **Goal**: Identify domain gaps
- **Timeline**: 3–4 hours

#### Path C: Ensemble Redesign
- **Action**: Train 4–5 **full independent models** (not K-fold)
  - Each model: full train set with different seed
  - Generate test predictions from each
  - Average test predictions (true soft-vote)
- **Goal**: Validate ensemble with correct test prediction averaging
- **Timeline**: 4–5 hours (training) + 1 hour (analysis)

---

## Immediate Decisions

### Should We Select These Submissions?
- **candidate_kf5_seed45_r04.csv** (0.75316): NO — worse than baseline (0.75647)
- **candidate_kf5_seed42454445_softvote_r04.csv** (0.50247): **DEFINITELY NOT** — catastrophic failure

### Recommended Action
- **Select**: `candidate_01_R04.csv` (0.75647, best known)
- Keep seed45 as a monitored alternative signal (not final conclusion).
- Re-run ensemble only after fixing probability-source and join logic.

---

## Next Steps (Priority Order)

1. **Immediate (1 hour)**:
   - Unselect the two failed submissions
   - Select `candidate_01_R04.csv` as one finalized choice
   - Document this analysis

2. **Short-term (2–4 hours)**:
   - Execute Path A: Understand R04 hyperparams
   - If successful, attempt slight tuning for +0.001 gain

3. **Medium-term (4–7 hours)**:
   - Execute Path C: Full independent seed ensemble with test predictions
   - Benchmark against R04

4. **Fallback**:
   - If no progress, hold R04 + explore different architectures (DistilBERT, Albert) or data strategies (augmentation, back-translation)

---

## Lessons Learned

1. **OOF is not public**: Domain shift can invalidate validation metrics
2. **K-fold OOF doesn't guarantee ensemble quality**: Averaging OOF probs ≠ averaging test preds
3. **Baseline comparison is critical**: Always measure against previous best before declaring victory
4. **Single seed is high-variance**: 0.8355 OOF → 0.75316 public shows randomness in test predictions
5. **Public/private split matters**: 33% public requires trend-based judgement, not one-shot judgement

---

## Files Modified
- This analysis: `reports/day1_leaderboard_analysis_2026-04-25.md`
