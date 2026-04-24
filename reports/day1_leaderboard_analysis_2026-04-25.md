# Day 1 Leaderboard Analysis: Critical Findings
**Date**: 2026-04-25  
**Status**: 🚨 Significant OOF↔Public Divergence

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

## Critical Issues Identified

### 🔴 Issue 1: Massive OOF↔Public Divergence (Seed 45)
**Observation**: 
- OOF accuracy: 0.8355 (excellent on validation folds)
- Public score: 0.75316 (9% lower than OOF)
- Gap magnitude: 0.08234 (extremely unusual)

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

**Impact**: 
- K-fold OOF is **not a reliable proxy** for public leaderboard on this dataset
- Invalidates entire multi-seed ensemble strategy built on OOF optimization

---

### 🔴 Issue 2: Soft-Vote Ensemble Catastrophic Failure (Score 0.50247)
**Observation**:
- 4-seed soft-vote score: 0.50247 (50% accuracy, random-like performance)
- Expected: ~0.8360 based on constituent seeds' OOF scores

**Root Cause Analysis**:
1. **Incorrect ensemble formula**:
   - Hypothesis: Soft-vote computed on OOF folds, not on test set predictions
   - Issue: `generate_softvote_ensemble.py` reads OOF probabilities (trained on fold-specific models)
   - But each fold model may have **different decision boundaries** (e.g., fold 1 might prefer class 1, fold 2 prefers class 0)
   - Averaging OOF probs from different models ≠ valid ensemble

2. **Label mismatch or encoding error**:
   - OOF CSV may have 0-indexed labels (0, 1) but test submission expects 1-indexed (1, 2)
   - Or: soft-vote formula inadvertently flipped or miscalculated

3. **Missing test-set predictions**:
   - Script averages **OOF probabilities** (fold validation), not **test probabilities**
   - True ensemble should average predictions on test set from each seed's trained model
   - Current approach: training on fold-specific models with no shared test path

**Impact**: 
- Soft-vote ensemble is **fundamentally broken** for this setup
- Needs complete redesign: train 4 full models independently, average their test predictions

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

### Fundamental Problem
The dataset exhibits **strong domain shift** between train/validation (OOF) and test (public):

- **OOF evaluation**: Stratified K-fold on same 2000 samples
  - Measures generalization within same distribution
  - Assumes test follows same distribution as training
  
- **Public test**: Likely from different source or collection period
  - Different label balance, text style, or difficulty
  - Violates i.i.d. assumption

### Evidence
- OOF scores 0.83+ (very high)
- Public scores ~0.756 (competitive but lower)
- Soft-vote worst: 0.502 (suggests fundamental mismatch)

---

## Implications for Day 2+ Strategy

### ❌ Invalidated Approaches
1. **Multi-seed soft-vote ensemble** (current form) — Broken, needs redesign
2. **OOF-based optimization** — Not predictive of public leaderboard
3. **Scaling training to more seeds** (Path B) — Won't help if OOF is meaningless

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
- Keep exploring, but don't finalize submissions until we understand R04's success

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

---

## Files Modified
- This analysis: `reports/day1_leaderboard_analysis_2026-04-25.md`
