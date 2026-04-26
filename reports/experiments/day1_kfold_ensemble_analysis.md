# Day 1 Analysis: 4-Seed K-Fold Ensemble & Submission Strategy

**Date**: 2026-04-25  
**Objective**: Validate multi-seed ensemble approach + select TWO submission candidates for TODAY

---

## Summary: Performance Across Seeds 42–45

| Seed | OOF Accuracy | OOF F1 | Fold Min | Fold Max | Fold Range | Status |
|------|--------------|--------|----------|----------|-----------|--------|
| 42 | 0.8255 | 0.8282 | 0.8075 | 0.8400 | 0.0325 | Baseline |
| 43 | 0.8275 | 0.8265 | 0.8100 | 0.8425 | 0.0325 | +0.002 |
| 44 | 0.8325 | 0.8363 | 0.8050 | 0.8475 | 0.0425 | +0.007 |
| **45** | **0.8355** | **0.8374** | **0.8175** | **0.8625** | **0.0450** | **BEST** |

**Key Findings**:
- **Seed variance**: 0.01 delta (42→45) confirms multi-seed diversity is meaningful
- **Fold stability**: All seeds show consistent ranges (0.025–0.045), no outlier distributions
- **Best anchor**: Seed 45 (OOF 0.8355, F1 0.8374) → **safe submission**
- **Ensemble potential**: 4-seed soft-vote averaging should smooth noise → **upside submission**

---

## TODAY's Submission Candidates

### Candidate 1: SAFE
**File**: `candidate_kf5_seed45_r04.csv`  
**Method**: Single best-performing seed  
**OOF Score**: 0.8355 (F1: 0.8374)  
**Rationale**: 
- Highest individual OOF
- Reproducible anchor for path selection
- Low risk, established performance

### Candidate 2: UPSIDE
**File**: `candidate_kf5_seed42454445_softvote_r04.csv`  
**Method**: 4-seed soft-vote (probability averaging)  
**Expected Score**: ~0.8360–0.8380 (hypothesis: ensemble smooths +0.0005–0.0025 on public test)  
**Rationale**:
- Combines diversity from 4 independent seeds
- Reduces single-seed noise via averaging
- Validates whether OOF↔Public correlation holds

---

## Fold-Level Breakdown (Seed 45 - Best Performer)

- **Fold 1**: Acc 0.8375, F1 0.8403
- **Fold 2**: Acc 0.8625, F1 0.8579 (best fold)
- **Fold 3**: Acc 0.8275, F1 0.8353
- **Fold 4**: Acc 0.8175, F1 0.8170 (most challenging)
- **Fold 5**: Acc 0.8325, F1 0.8370

**Observation**: Fold 4 underperformed (~0.82), but OOF macro-average still healthy. Suggests presence of hard cases; future 6-seed ensemble may help.

---

## Post-Submission Decision Paths

After public leaderboard scores appear (typically 1–2 hours after submission):

### Path A: Early Stopping Wins
**Condition**: Seed45 public score ≥ 0.8340 (close to OOF)  
**Decision**: Expand seed45-style training with early stopping callbacks to seeds 46–48  
**Target**: Validate early stopping adds 0.002–0.003 per seed

### Path B: Ensemble Wins  
**Condition**: 4-seed soft-vote public score > seed45 by ≥ 0.0005  
**Decision**: Generate 6-seed ensemble (add seeds 46–47), then 8-seed if variance small  
**Target**: Push ensemble ceiling to 0.837+

### Path C: Conservative Hold
**Condition**: Both seed45 and ensemble flat/regress on public  
**Decision**: Freeze seed45 as anchor, dedicate remaining budget to other techniques (data augmentation, architectural changes) on days 3–7  
**Target**: Avoid high-variance iterations; focus on fundamental improvements

---

## Next Actions

1. **Submit TODAY** (within 2 hours):
   - Safe: `candidate_kf5_seed45_r04.csv`
   - Upside: `candidate_kf5_seed42454445_softvote_r04.csv`

2. **Monitor public leaderboard** (1–2 hours post-submission):
   - Record both scores
   - Compare to OOF and Path A/B/C thresholds

3. **Execute Day 2 path** (conditional):
   - Path A, B, or C based on public feedback

4. **Document findings** in `reports/day1_leaderboard_feedback_summary.md`

---

## Technical Notes

- **K-fold strategy**: Stratified 5-fold, shuffle=True, random_state varies per seed
- **Model**: RoBERTa-base, 3 epochs, LR 2e-5, batch 16
- **Ensemble method**: Soft-vote (average OOF probabilities, argmax for final label)
- **OOF accumulation**: Per-fold predictions concatenated in original sample order
- **Reproducibility**: All seeds use explicit random_state seeds (42, 43, 44, 45)

