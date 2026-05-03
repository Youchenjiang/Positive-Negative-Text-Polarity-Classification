# Decision Log

## Purpose

This file is the long-term decision memory for the competition workflow.
It stores hypotheses, leaderboard evidence, and resulting decisions so that we do not repeat invalidated paths.

Primary source references used in this consolidation:
- `cursor_automated_commit_message_generat.md`
- `chat.json`
- `reports/experiments/day1_leaderboard_analysis_2026-04-25.md`
- `reports/experiments/day2_seed_comparison_2026-04-25.md`
- `reports/experiments/day1_kfold_ensemble_analysis.md`
- `reports/planning/leaderboard_gap_recovery_plan_2026-04-25.md`

---

## Pre-Day1 Reasoning (Before First K-fold Day Submissions)

### Initial model-family conclusion
- RoBERTa family outperformed sparse baselines and embedding-only baselines in local family benchmark.
- Decision at that time: keep `RoBERTa-base` as primary line, then optimize via focused experiments.

### Submission governance conclusion
- Local CV/OOF is not enough for this competition.
- Daily 2 submissions must be managed as:
  - `safe`: lowest regret candidate
  - `upside`: high information-gain candidate

### Key assumptions formed before Day1
1. Multi-seed K-fold candidates should reduce variance versus single split.
2. Soft-vote ensemble should be stronger than a single seed if probability aggregation is implemented correctly.
3. Public LB is noisy (33% of test), so trend matters more than one isolated score.

---

## Day1 Evidence and Decisions

### Observed submissions
- `candidate_kf5_seed45_r04.csv`: public `0.75316`
- `candidate_kf5_seed42454445_softvote_r04.csv`: public `0.50247` (catastrophic)

### What was learned
1. The old soft-vote result was invalid due to implementation error (OOF/test join mismatch), not model logic.
2. Seed45 K-fold result did not beat anchor `candidate_01_R04.csv` (`0.75647`).
3. High OOF alone cannot be trusted as a public-LB proxy in this dataset.

### Day1 decisions
- Mark old soft-vote file as historical invalid artifact.
- Fix pipeline to ensemble test probabilities only (`prob_0`, `prob_1`) with strict row alignment.

---

## Day2 Evidence and Decisions

### Observed submissions
- `candidate_kf5_seed42_r04_fix.csv`: public `0.74710`
- `candidate_kf5_seed4244_softvote_r04_fix.csv`: public `0.75179`

### Comparative deltas (vs current anchor)
- Anchor: `candidate_01_R04.csv` = `0.75647`
- Seed42-fix delta: `-0.00937`
- Corrected soft-vote (42+44) delta: `-0.00468`

### What was learned
1. Corrected soft-vote is valid and better than corrected single-seed42 (+0.00469).
2. Corrected soft-vote still does not beat anchor.
3. Repeating seed-only variants is low information gain under limited submission budget.

### Day2 decisions
- Keep `candidate_01_R04.csv` as safe anchor.
- Treat corrected soft-vote as a secondary/hedge candidate, not the primary anchor.
- Move Day3+ to orthogonal branch testing, not more seed-only submissions.

---

## Active Decision Rules (Current)

1. Safe anchor remains `candidate_01_R04.csv` until a candidate beats it on public LB.
2. If a new track loses to anchor by more than `0.0040` for 2 validations, stop that track.
3. Do not submit two near-identical candidates on the same day.
4. Prioritize orthogonal information gain for upside slots.

---

## Invalidated / De-prioritized Paths

- Invalidated artifact:
  - `candidate_kf5_seed42454445_softvote_r04.csv` (broken old ensemble path)
- De-prioritized (for now):
  - Additional seed-only K-fold single-model variants as immediate upside
  - Broad sparse-model re-exploration without a new hypothesis

---

## Current Candidate Positioning

- Safe:
  - `candidate_01_R04.csv` (`0.75647`)
- Secondary hedge:
  - `candidate_kf5_seed4244_softvote_r04_fix.csv` (`0.75179`)
- Not recommended as safe:
  - `candidate_kf5_seed42_r04_fix.csv` (`0.74710`)

---

## Day3 Kickoff Clarification (Recorded)

1. `candidate_01_R04.csv` is the **anchor baseline**, not the Day3 upside target file.
2. Day3 submission design:
   - Safe slot can reuse anchor for stability.
   - Upside slot must be a **new orthogonal candidate** with different error structure.
3. Corrected soft-vote has been validated as a real method (not broken), but still trails anchor in current public evidence.
4. Therefore, Day3 objective is not "retry seed variants"; it is "collect route-level evidence from one orthogonal branch."

---

## Day3 Orthogonal Candidate Build (In Progress)

### Build objective
- Create one cross-backbone upside candidate via soft-vote:
  - RoBERTa probability branch
  - DeBERTa probability branch

### Engineering notes
1. `microsoft/deberta-v3-base` training collapsed in current environment (`OOF ~ 0.5000`) and is marked as unstable for current run.
2. Added an explicit `--fp16` flag to `scripts/train/roberta_kfold_ensemble_v2.py` so mixed precision is opt-in instead of always enabled.
3. Switched Day3 orthogonal branch to `microsoft/deberta-base`, which produced stable 5-fold output (`OOF accuracy=0.8160`, `OOF f1=0.8180`).

### Day3 upside candidate artifact
- `submission_candidates/submitted_frozen/candidate_day3_roberta_seed42_plus_deberta_base_seed42_softvote.csv`
- Built from:
  - `reports/artifacts/test_prob_seed42_r04_fix.csv`
  - `reports/artifacts/test_prob_deberta_base_seed42.csv`

### Orthogonality signal (prediction disagreement)
- RoBERTa seed42 vs DeBERTa-base seed42: `9.11%`
- RoBERTa seed42 vs cross-backbone soft-vote: `4.79%`
- DeBERTa-base seed42 vs cross-backbone soft-vote: `4.32%`

---

## Day3 Public Evidence Update (2026-04-27)

### Observed submission
- `candidate_day3_roberta_seed42_plus_deberta_base_seed42_softvote.csv`: public `0.75399`

### Comparative deltas
- vs anchor `candidate_01_R04.csv` (`0.75647`): `-0.00248`
- vs previous upside `candidate_kf5_seed4244_softvote_r04_fix.csv` (`0.75179`): `+0.00220`

### What was learned
1. Cross-backbone soft-vote adds useful orthogonal signal and improves over prior RoBERTa-only upside.
2. Equal-weight averaging still underperforms anchor, so this branch is not yet eligible for safe role.
3. This branch should be continued with weighting/calibration, not abandoned or replaced by seed-only retries.

### Day3 decision
- Keep `candidate_01_R04.csv` as safe anchor.
- Keep cross-backbone line as active upside branch.
- Day3 next test priority: weighted soft-vote (`RoBERTa:DeBERTa = 0.7:0.3`, then `0.8:0.2` if needed).

### Day3 weighted follow-up artifacts (ready to submit)
- `submission_candidates/submitted_frozen/candidate_day3_roberta70_deberta30_softvote.csv`
- `submission_candidates/day4_queue/candidate_day3_roberta80_deberta20_softvote.csv`
- Diversity checks vs anchor:
  - `roberta70_deberta30` vs `candidate_01_R04`: `10.67%` disagreement
  - `roberta80_deberta20` vs `candidate_01_R04`: `10.25%` disagreement

---

## Day3 Final Update (Quota Fully Used)

### Day3 executed submissions (2/2 used)
1. `candidate_day3_roberta_seed42_plus_deberta_base_seed42_softvote.csv`: public `0.75399`
2. `candidate_day3_roberta70_deberta30_softvote.csv`: public `0.75399`

### Interpretation
1. Weighted `0.7/0.3` is a different file (different hash and row-level predictions) but produced the same Day3 public score under the 33% split.
2. Cross-backbone branch remains valid as an upside/hedge line, but still trails anchor `candidate_01_R04.csv` (`0.75647`) by `-0.00248`.
3. Day3 submission quota is exhausted; no additional Day3 uploads should be attempted.

### Day4 pre-queued action
- Submit `submission_candidates/day4_queue/candidate_day3_roberta80_deberta20_softvote.csv` as first upside probe.
- Keep safe slot on `submission_candidates/submitted_frozen/candidate_01_R04.csv` unless new evidence overturns anchor.

---

## Next Update Protocol

For each new leaderboard submission, append:
- date
- file
- role (`safe`/`upside`)
- public score
- delta vs current anchor
- decision (`keep`/`downgrade`/`stop track`)
- next action

---

## Filename Governance (Operational)

1. Kaggle-submitted files are immutable identifiers and must not be renamed.
2. New candidate files must follow the active naming template in `reports/planning/leaderboard_gap_recovery_plan_2026-04-25.md`.
3. The frozen filename list is tracked in `submission_candidates/README.md`.

---

## Day4 Planning Update (2026-04-27 Night)

### Confirmed model selection for current cycle
1. Keep only two active backbones for immediate optimization:
   - `roberta-base`
   - `microsoft/deberta-base`
2. Keep `microsoft/deberta-v3-base` out of mainline until separate stability recovery evidence exists.

### Decision adjustment
1. Weighted soft-vote remains valid but is now considered near-saturation after `0.7/0.3` no-overwrite evidence.
2. Next upside slots should shift from pure weight tweaks to:
   - calibration-first blending
   - OOF-based stacking
3. OOF is not a submission artifact; it is the training signal for meta-combination and calibration decisions.

### Immediate operational rule
1. Day4 queue still executes `0.8/0.2` as the first upside probe.
2. After that probe, prioritize one branch per slot:
   - branch A: calibrated blend
   - branch B: OOF stacking
3. If both branches underperform anchor by more than the stop threshold under repeated checks, open pseudo-label branch with strict confidence filtering.

---

## Day4 Public Evidence Update (2026-04-27 Late)

### Observed submission
- `candidate_day3_roberta80_deberta20_softvote.csv` (Day4 probe A; frozen filename kept): public `0.75151`

### Comparative deltas
- vs anchor `candidate_01_R04.csv` (`0.75647`): `-0.00496`
- vs Day3 weighted `0.7/0.3` (`0.75399`): `-0.00248`

### What was learned
1. Moving weight from `0.7/0.3` to `0.8/0.2` reduced public performance.
2. Pure weight-step continuation is now low expected value under current quota constraints.
3. Cross-backbone branch remains potentially useful, but must move to method-level changes rather than ratio-only tweaks.

### Day4 decision
1. De-prioritize additional weight-only submissions.
2. Next upside slot should test OOF stacking as a single-variable method change.
3. Keep calibration as a separate follow-up branch, not combined with stacking in the same submission.

---

## Day4 Method-Change Evidence Update (2026-04-27 Night)

### Observed submission
- `candidate_day4_upside_roberta_deberta_oof_stacking_v1.csv`: public `0.75564`

### Comparative deltas
- vs anchor `candidate_01_R04.csv` (`0.75647`): `-0.00083`
- vs Day4 `0.8/0.2` weighted probe (`0.75151`): `+0.00413`
- vs Day3 `0.7/0.3` weighted run (`0.75399`): `+0.00165`

### What was learned
1. OOF stacking is materially stronger than pure Day4 weight continuation under the same base model pool.
2. The cross-backbone route is still valid when moved from ratio tuning to method-level combination.
3. Stacking is now the best non-anchor candidate observed so far in this branch.

### Decision
1. Promote OOF stacking to primary upside/hedge candidate.
2. Keep `candidate_01_R04.csv` as anchor because overwrite condition is not met yet.
3. Next test remains single-variable: calibration-only submission, separated from stacking.

---

## Day5 External Model Reference Intake (Perplexity Notes)

### Purpose
- Record model expansion candidates as references only, without changing the current Day4-validated core decision yet.

### Candidate shortlist (tweet-specialized or high-generalization)
1. `cardiffnlp/twitter-roberta-base-sentiment-latest`
2. `finiteautomata/bertweet-base-sentiment-analysis`
3. `Elron/deberta-v3-large-sentiment`
4. `siebert/sentiment-roberta-large-english`

### Current stance
1. Keep active base pool unchanged for immediate comparisons: `roberta-base + microsoft/deberta-base`.
2. Treat new backbones as controlled expansion branch (one new backbone variable at a time).
3. Prioritize method variables first (stacking/calibration), then expand model pool only if incremental evidence stalls.

### Entry gates for adding a new model to ensemble pool
1. Must produce valid OOF + test probability artifacts with existing integrity checks.
2. Must show useful complementarity (prediction disagreement/correlation signal) vs current strongest hedge.
3. Must improve either OOF blend metrics or public upside evidence without violating stop-loss rules.

### Day5 first expansion run status
1. Completed one external reference trial with `cardiffnlp/twitter-roberta-base-sentiment-latest` (inference-only, no task fine-tune).
2. Artifacts generated:
   - `reports/artifacts/twitter_roberta_latest_train_prob_day5.csv`
   - `reports/artifacts/test_prob_twitter_roberta_latest_day5.csv`
   - `submission_candidates/day5_queue/candidate_day5_upside_twitter_roberta_latest_zeroft.csv`
3. Local proxy metrics on train:
   - accuracy: `0.7235`
   - f1: `0.6584`
4. Interpretation:
   - zero-shot direct transfer quality is weaker than current core branch.
   - keep as exploratory candidate only until public-LB evidence confirms additive value.

---

## Day5 Third-Model Formalization Decision (Current)

### Why this decision is not a random model add
1. Two-model RoBERTa + DeBERTa stacking already recovered most of the public-LB gap but still did not overwrite the anchor.
2. Pure soft-vote weight movement has shown diminishing returns after the `0.7/0.3` tie and `0.8/0.2` regression.
3. The next logical variable is therefore model-pool heterogeneity, not another ratio sweep.

### Third backbone role
- Selected third-model direction: `Elron/deberta-v3-large-sentiment`.
- Research role: task-specialized sentiment prior, not merely a larger generic model.
- Expected value: provide complementary sentiment-boundary evidence for ambiguous, mixed, or "seems-positive-but-not-obvious" texts.

### Required upgrade before using final submission budget
1. Treat the current Elron zero-shot artifacts as exploratory only.
2. Build a formal 5-fold fine-tuned Elron branch with the same governance as the first two models:
   - raw text input unless a controlled normalization study says otherwise
   - stratified folds
   - max length 128
   - weight decay 0.01
   - no label smoothing for the first formal run
   - strict `row_id`, probability, and OOF/test alignment checks
3. Only after valid OOF + test probabilities exist, generate final three-model candidates:
   - three-way OOF stacking
   - conservative three-way soft-vote

### Final-submission control
1. With only four submissions left, do not submit the current zero-shot Elron candidate unless no fine-tuned artifact can be produced.
2. Use the first two remaining submissions for the two cleanest third-model tests:
   - formal three-model stacking
   - formal conservative three-model soft-vote
3. Use the final two submissions only for evidence-driven adjustments from those results.

---

## Day5 Formal Third-Model Build Result

### Formal Elron branch
- Model: `Elron/deberta-v3-large-sentiment`
- Run type: 5-fold fine-tune with binary classification head
- OOF accuracy: `0.863500`
- OOF f1: `0.863432`
- OOF logloss: `0.591782`
- Submission: `submission_candidates/day5_queue/candidate_day5_formal_elron_deberta_v3_large_kfold.csv`
- Test label counts: `{0: 5469, 1: 5531}`

### Formal three-model candidates
1. `candidate_day5_formal_3way_stacking_elron_kfold.csv`
   - OOF accuracy: `0.867000`
   - OOF f1: `0.867000`
   - OOF logloss: `0.350544`
   - Test label counts: `{0: 5448, 1: 5552}`
2. `candidate_day5_formal_softvote_r50_d20_e30.csv`
   - Weights: RoBERTa `0.50`, DeBERTa-base `0.20`, Elron `0.30`
   - Test label counts: `{0: 5420, 1: 5580}`

### Decision
1. Promote formal three-model stacking to the first recommended next submission.
2. Keep formal conservative soft-vote as the second recommended next submission.
3. Do not prioritize the zero-shot Elron candidate now that the fine-tuned branch exists.

---

## Day5 Public Evidence Update

### Observed submission
- `candidate_day5_formal_3way_stacking_elron_kfold.csv`: public `0.78925`

### Comparative deltas
- vs previous anchor `candidate_01_R04.csv` (`0.75647`): `+0.03278`
- vs Day4 two-model OOF stacking (`0.75564`): `+0.03361`
- vs Day3 best cross-backbone soft-vote (`0.75399`): `+0.03526`

### What was learned
1. Formal third-model fine-tuning is the first route-level breakthrough after several small or negative blending probes.
2. The improvement is too large to explain as a minor weighting artifact; it validates the research hypothesis that task-specialized sentiment pretraining adds missing information for ambiguous polarity texts.
3. OOF stacking remains a valid fusion method, but the decisive factor was upgrading the model pool with a properly fine-tuned third backbone.

### Decision
1. Promote `candidate_day5_formal_3way_stacking_elron_kfold.csv` to the new public anchor.
2. Freeze the submitted filename under `submission_candidates/submitted_frozen/`.
3. Use the remaining same-day slot, if available, for the conservative formal three-model soft-vote only as a clean method-risk hedge.

### Second Day5 comparison submission
- `candidate_day5_formal_softvote_r50_d20_e30.csv`: public `0.77548`

### Comparative deltas
- vs new stacking anchor `candidate_day5_formal_3way_stacking_elron_kfold.csv` (`0.78925`): `-0.01377`
- vs previous pre-Day5 anchor `candidate_01_R04.csv` (`0.75647`): `+0.01901`
- vs Day4 two-model OOF stacking (`0.75564`): `+0.01984`

### What was learned
1. The third model itself is genuinely useful: even a fixed conservative soft-vote beats all pre-Day5 public submissions.
2. OOF logistic stacking is still the stronger fusion strategy: it beats the conservative soft-vote by `+0.01377`.
3. The final paper should separate these findings:
   - model-pool expansion produced the major breakthrough
   - learned stacking produced the best exploitation of that expanded pool

### Updated decision
1. Keep formal three-model stacking as the primary final candidate.
2. Keep formal three-model soft-vote as the best hedge/second candidate.
3. Do not return to two-model-only blending unless private-risk analysis demands a conservative fallback.

---

## Day6 Final Submission Conclusion (Before Private Score)

### Final-day submissions
1. `candidate_final_3way_stacking_c03_elron_kfold.csv`: public `0.78815`
2. `candidate_final_softvote_r05_d45_e50_oofopt.csv`: public `0.78760`

### Comparative deltas
- vs Day5 best `candidate_day5_formal_3way_stacking_elron_kfold.csv` (`0.78925`):
  - C=0.3 stacking: `-0.00110`
  - OOF-optimized soft-vote: `-0.00165`
- vs pre-third-model anchor `candidate_01_R04.csv` (`0.75647`):
  - C=0.3 stacking: `+0.03168`
  - OOF-optimized soft-vote: `+0.03113`

### Final selection before private leaderboard
1. Select `candidate_day5_formal_3way_stacking_elron_kfold.csv` as the primary final candidate because it has the highest public score (`0.78925`) and is the validated breakthrough line.
2. Select `candidate_final_softvote_r05_d45_e50_oofopt.csv` as the second final candidate because it is a high-scoring method-diverse hedge.
3. Do not select `candidate_final_3way_stacking_c03_elron_kfold.csv` despite its higher public score than soft-vote because it is highly correlated with the primary stacking family.

### Paper-facing conclusion
1. Day6 confirms the final gain is robust across multiple three-model variants.
2. The strongest single submission remains learned OOF stacking.
3. The second selected submission should diversify fusion risk rather than chase a tiny public score difference inside the same stacking family.

---

## Private Leaderboard Final Result

### Selected submissions
1. `candidate_day5_formal_3way_stacking_elron_kfold.csv`
   - Public score: `0.78925`
   - Private score: `0.79796`
2. `candidate_final_softvote_r05_d45_e50_oofopt.csv`
   - Public score: `0.78760`
   - Private score: `0.79769`

### Final score and rank
- Final score: `0.79796`
- Displayed final rank: `20`

### What was confirmed
1. The Day5 formal three-model stacking candidate remained the best candidate on private score.
2. The optimized soft-vote hedge was very close on private score and outperformed the C=0.3 stacking variant.
3. The final two-submission strategy was reasonable: one best stacking candidate plus one method-diverse hedge.

### Final decision for report
1. Present `candidate_day5_formal_3way_stacking_elron_kfold.csv` as the best final model.
2. Present `candidate_final_softvote_r05_d45_e50_oofopt.csv` as the final hedge model.
3. Emphasize that third-model formalization was the main improvement, and stacking was the best final fusion method.
