# Leaderboard Gap Recovery Plan (2026-04-25)

Update note (same day): Day 1 submission quota has been used. Plan below is revised to start from Day 2 with corrected ensemble pipeline and score-threshold decision gates.

Update note (2026-04-26): `candidate_kf5_seed42_r04_fix.csv` scored 0.74710 on public LB, which is below both `candidate_01_R04` (0.75647) and `candidate_kf5_seed45_r04` (0.75316). The K-fold seed42 safe-track is therefore downgraded from anchor status.
Update note (2026-04-27 night): model pool is now explicitly locked to `roberta-base + microsoft/deberta-base` for Day4-Day5 execution. Pure weight-only exploration is de-prioritized after no overwrite signal at `0.7/0.3`; next upside steps are calibration-first blending and OOF stacking.
Update note (2026-04-27 late): `candidate_day3_roberta80_deberta20_softvote.csv` (Day4 probe A; frozen filename kept) scored 0.75151 (delta vs anchor: -0.00496), confirming no gain from further ratio-only continuation.
Update note (2026-04-27 night 2): `candidate_day4_upside_roberta_deberta_oof_stacking_v1.csv` scored 0.75564 (delta vs anchor: -0.00083), becoming the strongest non-anchor line in the Day4 cycle.
Update note (2026-04-30): Day5 references now include tweet-specialized expansion candidates (`twitter-roberta-latest`, `BERTweet sentiment`, `DeBERTa-v3-large sentiment`, `SiEBERT`) with strict single-variable entry gates.
Update note (2026-04-30 night): first external trial `twitter-roberta-base-sentiment-latest` (no fine-tune) has been generated as an exploratory candidate; local proxy quality is below current core branch and awaits public evidence.
Update note (2026-05-01): remaining submission budget is now treated as a third-model formalization sprint. The selected third backbone is `Elron/deberta-v3-large-sentiment`, but zero-shot artifacts are exploratory only; the final line requires fine-tuned 5-fold OOF/test probabilities before three-model stacking or soft-vote submission.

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
- scripts/train/roberta_kfold_ensemble_v2.py

Recommended baseline command (R04-like profile + K-fold):

```bash
python scripts/train/roberta_kfold_ensemble_v2.py \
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
  --submission-output submission_candidates/archive_experiments/candidate_kf5_seed42_r04.csv \
  --test-prob-output reports/artifacts/test_prob_seed42_r04.csv \
  --oof-output reports/artifacts/roberta_kfold_oof_seed42_r04.csv \
  --report-output reports/experiments/roberta_kfold_report_seed42_r04.md
```

Recommended multi-seed command variants:
- seed=43, output suffix seed43
- seed=44, output suffix seed44

Correct soft-vote command (must use test probability files, not OOF):

```bash
python scripts/ensemble/generate_softvote_ensemble.py \
  --inputs reports/artifacts/test_prob_seed42_r04.csv reports/artifacts/test_prob_seed43_r04.csv reports/artifacts/test_prob_seed44_r04.csv \
  --output submission_candidates/archive_experiments/candidate_kf5_seed424344_softvote_r04.csv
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
- reports/artifacts/test_prob_seed42_r04.csv
- reports/artifacts/test_prob_seed44_r04.csv
- submission_candidates/submitted_frozen/candidate_kf5_seed4244_softvote_r04_fix.csv

Executed Day2 result:
1. Submitted safe candidate: `candidate_kf5_seed42_r04_fix.csv`
2. Public score: 0.74710 (failed against anchor 0.75647 by -0.00937)
3. Decision: seed42 K-fold path is not eligible as safe candidate.

Decision rule (required after Day 2 public feedback):
- If `soft-vote >= safe + 0.0010`: treat soft-vote as new primary upside path, expand to 3-seed/5-seed ensemble.
- If `|soft-vote - safe| < 0.0010`: keep both candidates in pool; do not conclude superiority yet.
- If `soft-vote <= safe - 0.0020`: pause ensemble expansion and return to single-model robust variants.
- If a new track loses to anchor by more than `0.0040` for 2 validations, stop that track and reallocate quota to orthogonal candidates.

### Day 3: Evidence Consolidation + Orthogonal Branch Setup

Known Day2+ outcomes:
1. `candidate_kf5_seed42_r04_fix.csv` = 0.74710
2. `candidate_kf5_seed4244_softvote_r04_fix.csv` = 0.75179
3. Current anchor remains `candidate_01_R04.csv` = 0.75647
4. Day3 cross-backbone upside `candidate_day3_roberta_seed42_plus_deberta_base_seed42_softvote.csv` = 0.75399

Interpretation:
- Corrected soft-vote is valid (beats seed42-fix by +0.00469), but still below anchor by -0.00468.
- Continue using R04 as safe anchor.
- Do not spend Day3 quota on additional seed-only variants unless they are part of a new orthogonal architecture test.
- Cross-backbone equal-weight soft-vote is a valid active branch:
  - better than previous upside by +0.00220
  - still below anchor by -0.00248
  - continue branch with weighted blending/calibration.

Day3 tasks:
1. Finalize one orthogonal branch: cross-backbone (`RoBERTa + DeBERTa`) or pseudo-label branch (choose one).
2. Generate 1 candidate from that branch with strict integrity checks.
3. Preserve submission diversity: one safe + one orthogonal upside.

Day3 submission plan:
1. Safe: `candidate_01_R04.csv`.
2. Upside: first orthogonal candidate (not seed-only K-fold variant).

Day3 outcome and rule update:
- Outcome: orthogonal candidate improved upside quality but did not beat anchor.
- Rule trigger: "improve upside but not anchor-overwrite" => keep branch alive and run one controlled weighted-ensemble follow-up.
- Final Day3 execution note:
  - `candidate_day3_roberta_seed42_plus_deberta_base_seed42_softvote.csv` = `0.75399`
  - `candidate_day3_roberta70_deberta30_softvote.csv` = `0.75399`
  - Day3 quota fully used (2/2); remaining variants must move to Day4 queue.

### Day 4: Orthogonal Branch Expansion (Single Variable Blocks)

Execute only within the chosen orthogonal branch from Day3.

Tasks:
1. Run 2 tightly scoped variants (one factor per run):
   - Variant A: weighted soft-vote `0.7 * RoBERTa + 0.3 * DeBERTa`
   - Variant B: weighted soft-vote `0.8 * RoBERTa + 0.2 * DeBERTa`
2. Record public deltas vs anchor and vs previous orthogonal submission.
3. Keep submission pair as safe + best orthogonal.

Day4 stop rule:
- If orthogonal branch loses to anchor by >0.004 for 2 consecutive submissions, pause that branch.

Prepared files (generated):
- `submission_candidates/submitted_frozen/candidate_day3_roberta70_deberta30_softvote.csv`
- `submission_candidates/submitted_frozen/candidate_day3_roberta80_deberta20_softvote.csv` *(submitted on Day4; frozen filename kept for traceability)*

Day4 queue priority:
1. Safe: `submission_candidates/submitted_frozen/candidate_01_R04.csv` (anchor preservation).
2. Upside: `submission_candidates/submitted_frozen/candidate_day3_roberta80_deberta20_softvote.csv`.

Day4 additional directive (updated):
1. Execute queued `0.8/0.2` probe first.
2. Do not continue dense weight sweep after that probe unless overwrite signal appears.
3. Use remaining optimization bandwidth for:
   - calibration branch on existing OOF/test probabilities
   - OOF stacking branch with leakage-safe meta training
4. Result status after probe:
   - `0.8/0.2` underperformed anchor and `0.7/0.3`; weight-only continuation is now paused.
5. Method-change follow-up result:
   - OOF stacking recovered most of the anchor gap and outperformed Day4 weight probe by `+0.00413`.

### Day 5: Branch Selection and Pool Lock

Tasks:
1. Promote Day5 from "try another external model" to "formalize the third backbone."
2. Build a fine-tuned `Elron/deberta-v3-large-sentiment` 5-fold branch with the same artifact standard as RoBERTa and DeBERTa.
3. Produce OOF and test probabilities before any final submission candidate is trusted.
4. Compare only clean three-model candidates:
   - formal three-way OOF stacking
   - conservative three-way soft-vote
5. Reproduce each selected candidate once to ensure file integrity and deterministic pipeline behavior.

Submission plan:
1. Do not spend remaining submission budget on zero-shot Elron unless fine-tuning becomes infeasible.
2. First remaining slot target: formal three-model stacking.
3. Second remaining slot target: formal conservative three-model soft-vote.
4. Reserve the last two slots for targeted adjustments based on public evidence.

Day5 branch selection refresh:
1. Candidate comparison order:
   - anchor (`candidate_01_R04.csv`)
   - calibrated blend candidate
   - OOF stacking candidate
2. If both non-anchor candidates fail stop-loss criteria, open one high-confidence pseudo-label experiment only (single controlled branch).
3. Immediate Day5 priority after Day4 late evidence:
   - submit one OOF stacking candidate first (single-variable method test)
   - evaluate calibration in a separate submission/event for clean attribution
4. Updated priority after stacking evidence:
   - keep OOF stacking as primary upside hedge
   - run one calibration-only candidate next to decide if it can close the remaining `0.00083` gap

### Day 6-7: Conservative Finalization

Tasks:
1. No new architecture families.
2. Use only locked pool candidates.
3. Day 6: safe anchor + strongest alternate by latest evidence.
4. Day 7: safe anchor + final hedge candidate (highest diversity with bounded downside).

## 7) Candidate Naming Convention

Use this format for **new** files to avoid confusion:

candidate_day<d>_<role>_<family_or_blend>_<recipe>.csv

Example:
- candidate_day4_safe_roberta_r04_anchor.csv
- candidate_day4_upside_roberta80_deberta20_softvote.csv

Frozen-file policy:
- Already submitted Kaggle files are immutable identifiers and must not be renamed.
- Frozen list is maintained in `submission_candidates/README.md`.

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

1. Keep `candidate_01_R04.csv` as safe anchor until public evidence overturns it.
2. Select and execute exactly one orthogonal branch for Day3 second submission.
3. Track `delta_to_anchor` and apply stop-loss (`>0.004` loss for 2 submissions) strictly.
4. Avoid additional seed-only submissions until orthogonal branch evidence is collected.

Day5 extension guardrail:
5. For external model references, introduce only one new backbone per cycle, and require OOF/test integrity + complementarity evidence before pool promotion.
6. Current selected third backbone is `Elron/deberta-v3-large-sentiment`; other external references are frozen unless this branch fails to produce valid fine-tuned artifacts.

Formal third-model result update:
7. The selected Elron branch completed 5-fold fine-tuning with OOF accuracy `0.863500` and OOF f1 `0.863432`.
8. Formal three-model stacking produced OOF accuracy `0.867000`, making it the highest local OOF combination in this sprint.
9. Next submission order:
   - first: `submission_candidates/submitted_frozen/candidate_day5_formal_3way_stacking_elron_kfold.csv`
   - second: `submission_candidates/day5_queue/candidate_day5_formal_softvote_r50_d20_e30.csv`

Day5 public result update:
10. `candidate_day5_formal_3way_stacking_elron_kfold.csv` scored `0.78925`, improving over the prior anchor by `+0.03278`.
11. `candidate_day5_formal_softvote_r50_d20_e30.csv` scored `0.77548`, improving over the prior anchor by `+0.01901` but trailing formal stacking by `-0.01377`.
12. The new strategic anchor is the formal three-model stacking line unless a later private-risk hedge gives a better public/private balance.
13. The conservative soft-vote becomes the clean second candidate because it verifies that the third model, not only the meta learner, is responsible for the Day5 uplift.

Day6 final upload result update:
14. `candidate_final_3way_stacking_c03_elron_kfold.csv` scored `0.78815`; it is close to the Day5 stacking anchor but remains a same-family variant.
15. `candidate_final_softvote_r05_d45_e50_oofopt.csv` scored `0.78760`; it is slightly lower on public LB but offers a method-diverse hedge.
16. Final selected pair before private score:
   - primary: `candidate_day5_formal_3way_stacking_elron_kfold.csv`
   - hedge: `candidate_final_softvote_r05_d45_e50_oofopt.csv`
