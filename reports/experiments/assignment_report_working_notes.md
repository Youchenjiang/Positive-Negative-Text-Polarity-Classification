# Kaggle Assignment Report Draft

> Working notes only. The final English submission source is
> `reports/experiments/assignment_report_final_en.md`.

> File name for ee-class submission: `<studentID>_<name>_kaggle2.docx`  
> Final CSV file name for ee-class submission: `<studentID>_<name>_kaggle2.csv`

## 1. Task Overview

This assignment is based on the in-class Kaggle competition **Positive/Negative: Text Polarity Classification 26**. The goal is to classify each input text into one of two polarity labels:

- `0`: negative
- `1`: positive

The evaluation metric is categorization accuracy. A prediction is counted as correct when the submitted `LABEL` matches the hidden ground-truth label for the corresponding `row_id`.

The challenge is not only binary classification itself. The competition description states that the boundary between positive and negative is vague. Some texts contain mixed sentiment, and the final label may depend on the overall tone or the ending of the sentence. The training set is also much smaller than the test set, which makes validation and overfitting control important.

## 2. Dataset and Submission Format

The dataset contains three CSV files:

| File | Purpose |
|---|---|
| `dataset/train_2022.csv` | Training data with `TEXT` and `LABEL` |
| `dataset/test_no_answer_2022.csv` | Test data without labels |
| `dataset/sample_submission.csv` | Required Kaggle submission format |

Important format rules:

1. The submitted CSV must contain exactly two columns: `row_id` and `LABEL`.
2. The `row_id` order must match the test set.
3. The label values must be binary: `0` or `1`.

Before producing each submission, I checked row counts, label values, and probability-file alignment to avoid invalid submissions.

## 3. Environment and Reproducibility Setup

The implementation was written in Python. The main packages used were:

- `pandas` and `numpy` for data processing
- `scikit-learn` for sparse baselines and stacking meta-models
- `torch` and `transformers` for Transformer fine-tuning
- `huggingface_hub` for loading pretrained checkpoints

Hardware:

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU

Main reproducibility settings:

- Stratified K-fold validation
- Fixed random seed, mainly `42`
- Saved out-of-fold probabilities for training data
- Saved averaged test probabilities for ensemble generation
- Used strict `row_id` alignment before soft-voting or stacking

## 4. Baseline Experiments

I first built traditional sparse-text baselines to establish a reproducible lower bound.

The baseline models used TF-IDF features with Logistic Regression. Both word n-grams and character n-grams were tested because the dataset text is semi-processed and may contain short fragments, irregular spacing, or unusual punctuation.

Key baseline results:

| Experiment | Main Idea | Local OOF Accuracy |
|---|---|---:|
| Initial TF-IDF Logistic Regression | word + char TF-IDF | `0.6825` |
| Hypothesis-driven sparse baseline | controlled n-gram / normalization tests | `0.6875` |

These results showed that sparse features were useful but not sufficient for ambiguous polarity classification. The gap motivated the use of contextual Transformer models.

## 5. Transformer Model Experiments

### 5.1 RoBERTa as the First Strong Model

RoBERTa was selected as the first main Transformer model because it performed best among the early model-family experiments.

The strongest early RoBERTa configuration was named `R04`:

- model: `roberta-base`
- learning rate: `2e-5`
- epochs: `3`
- max length: `128`
- weight decay: `0.01`
- label smoothing: `0.0`

This model produced the early public leaderboard anchor:

| Candidate | Public Score |
|---|---:|
| `candidate_01_R04.csv` | `0.75647` |

### 5.2 K-fold Probability Artifacts

To reduce the risk of relying on a single validation split, I moved to stratified K-fold training and saved:

1. OOF probabilities for the training set
2. averaged test probabilities across folds
3. final Kaggle submission files

This also made later soft-voting and stacking possible.

One important engineering lesson was that ensembling must be done using test probability files, not by incorrectly joining test rows with training OOF predictions. An early incorrect ensemble scored only `0.50247`, so later ensemble scripts enforced strict probability columns and `row_id` alignment.

## 6. Two-model Fusion: RoBERTa + DeBERTa

The next step was to add `microsoft/deberta-base` as a second backbone. The reason was not simply to add another model, but to test whether a different Transformer architecture could provide complementary errors.

The DeBERTa-base 5-fold branch produced:

| Model | OOF Accuracy | OOF F1 |
|---|---:|---:|
| DeBERTa-base | `0.8160` | `0.8180` |

Several two-model fusion methods were tested:

| Candidate | Method | Public Score |
|---|---|---:|
| `candidate_day3_roberta_seed42_plus_deberta_base_seed42_softvote.csv` | equal-weight soft-vote | `0.75399` |
| `candidate_day3_roberta70_deberta30_softvote.csv` | weighted soft-vote 0.7/0.3 | `0.75399` |
| `candidate_day3_roberta80_deberta20_softvote.csv` | weighted soft-vote 0.8/0.2 | `0.75151` |
| `candidate_day4_upside_roberta_deberta_oof_stacking_v1.csv` | OOF logistic stacking | `0.75564` |

The two-model experiments showed that DeBERTa added some useful signal, but the improvement was limited. The best two-model stacking result still did not clearly beat the original RoBERTa anchor.

## 7. Third-model Formalization

After the two-model fusion results plateaued, I introduced a third model: `Elron/deberta-v3-large-sentiment`.

This was not treated as a random model addition. The reason for choosing it was that it is sentiment-specialized, so it could provide polarity-related information that general RoBERTa and DeBERTa models may lack.

I first tested it as a pretrained sentiment model, but the final version was not based on zero-shot inference. The exploratory run showed that the checkpoint contained useful sentiment signal, but it was not strong enough to become the final branch directly:

| Exploratory third-model probe | Value |
|---|---:|
| zero-shot Elron train proxy accuracy | `0.7750` |
| zero-shot Elron train proxy F1 | `0.7372` |
| zero-shot Elron train proxy logloss | `0.5758` |
| zero-shot test submission label counts | `{0: 7368, 1: 3632}` |
| early three-model ArchB stacking OOF accuracy | `0.8375` |
| early three-model ArchB stacking OOF F1 | `0.8361` |

This exploratory evidence was useful for deciding that the third model was worth formalizing, but it also showed that simple zero-shot inference was not the right final method. I therefore fine-tuned it using the same 5-fold protocol as the other Transformer models.

Important implementation detail:

- The original checkpoint has a sentiment classification head.
- For this binary task, I rebuilt it as a two-class classifier using `ignore_mismatched_sizes=True`.
- The script also repaired incompatible Hugging Face `id2label` metadata when needed.

Formal Elron 5-fold result:

| Model | OOF Accuracy | OOF F1 | OOF LogLoss |
|---|---:|---:|---:|
| fine-tuned Elron DeBERTa-v3-large sentiment | `0.8635` | `0.8634` | `0.5918` |

This was the first major route-level improvement and justified using the third model in the final ensemble.

## 8. Ensemble Methods

Two ensemble strategies were used.

### 8.1 Soft-vote

Soft-vote combines model probabilities with fixed weights. For example, the conservative three-model soft-vote used:

```text
p_positive =
  0.50 * p_roberta
+ 0.20 * p_deberta
+ 0.30 * p_elron
```

The final label was assigned by:

```text
LABEL = 1 if p_positive >= 0.5 else 0
```

### 8.2 OOF Stacking

Stacking uses each model's OOF positive-class probability as a feature. I trained a Logistic Regression meta-model on the training OOF predictions:

```text
X = [roberta_oof_prob_1, deberta_oof_prob_1, elron_oof_prob_1]
y = LABEL
```

Then I applied the trained meta-model to the three aligned test probability files.

This avoids training the meta-model on in-sample predictions and reduces leakage risk.

## 9. Final Results

The main public and private leaderboard results were:

| Candidate | Method | Public Score | Private Score |
|---|---|---:|---:|
| `candidate_01_R04.csv` | RoBERTa single-model anchor | `0.75647` | `0.76648` |
| `candidate_day4_upside_roberta_deberta_oof_stacking_v1.csv` | RoBERTa + DeBERTa stacking | `0.75564` | `0.76824` |
| `candidate_day5_formal_softvote_r50_d20_e30.csv` | three-model conservative soft-vote | `0.77548` | `0.78819` |
| `candidate_day5_formal_3way_stacking_elron_kfold.csv` | three-model OOF stacking | `0.78925` | `0.79796` |
| `candidate_final_3way_stacking_c03_elron_kfold.csv` | regularized three-model stacking | `0.78815` | `0.79728` |
| `candidate_final_softvote_r05_d45_e50_oofopt.csv` | OOF-optimized three-model soft-vote | `0.78760` | `0.79769` |

The results support two observations:

1. Adding the fine-tuned sentiment-specialized third model produced the largest improvement.
2. OOF stacking used the expanded model pool most effectively, while OOF-optimized soft-vote provided a strong private-score hedge.
3. The public/private ordering was mostly consistent for the best candidates: the best public model, `candidate_day5_formal_3way_stacking_elron_kfold.csv`, was also the best private model.

## 10. Final Submission Choice

The final selected pair was:

| Role | File | Public Score | Private Score | Reason |
|---|---|---:|---:|---|
| Primary | `candidate_day5_formal_3way_stacking_elron_kfold.csv` | `0.78925` | `0.79796` | best public and private score |
| Hedge | `candidate_final_softvote_r05_d45_e50_oofopt.csv` | `0.78760` | `0.79769` | method-diverse hedge using fixed-weight soft-vote |

Although `candidate_final_3way_stacking_c03_elron_kfold.csv` scored `0.78815`, I did not select it as the second final candidate because it is highly correlated with the primary stacking submission. The optimized soft-vote was slightly lower on public score but used a different fusion rule, making it a better private-score hedge.

The private leaderboard supported this decision: the optimized soft-vote hedge (`0.79769`) was slightly better than the regularized stacking variant (`0.79728`) on private score.

For ee-class, if only one CSV file should be submitted, I would submit the primary candidate and rename it as:

```text
<studentID>_<name>_kaggle2.csv
```

## 11. How to Reproduce the Main Procedure

### Step 1: Run sparse baselines

Relevant scripts:

```text
scripts/train/baseline.py
scripts/train/baseline_tuning.py
scripts/train/baseline_context_experiments.py
```

These scripts produce baseline reports under `reports/experiments/`.

### Step 2: Train RoBERTa K-fold model

Relevant script:

```text
scripts/train/roberta_kfold_ensemble_v2.py
```

Important outputs:

```text
reports/artifacts/roberta_kfold_oof_seed42_r04_fix.csv
reports/artifacts/test_prob_seed42_r04_fix.csv
```

### Step 3: Train DeBERTa-base K-fold model

The same K-fold training pipeline was used with:

```text
--model-name microsoft/deberta-base
```

Important outputs:

```text
reports/artifacts/deberta_base_kfold_oof_seed42.csv
reports/artifacts/test_prob_deberta_base_seed42.csv
```

### Step 4: Train the third model

Relevant script:

```text
scripts/train/third_model_kfold_finetune.py
```

Main command pattern:

```text
python scripts/train/third_model_kfold_finetune.py ^
  --model-name Elron/deberta-v3-large-sentiment ^
  --n-splits 5 ^
  --seed 42 ^
  --learning-rate 2e-5 ^
  --epochs 3.0 ^
  --batch-size 4 ^
  --eval-batch-size 16 ^
  --grad-accum 4 ^
  --max-len 128 ^
  --weight-decay 0.01 ^
  --warmup-steps 150 ^
  --label-smoothing 0.0 ^
  --fp16
```

Important outputs:

```text
reports/artifacts/elron_deberta_v3_large_sent_kfold_oof_seed42.csv
reports/artifacts/test_prob_elron_deberta_v3_large_sent_kfold_seed42.csv
reports/experiments/day5_elron_deberta_v3_large_sent_kfold_report.md
```

### Step 5: Generate stacking submission

Relevant script:

```text
scripts/ensemble/train_stacking_meta.py
```

This script takes OOF files for meta-model training and test probability files for final prediction.

### Step 6: Generate soft-vote submission

Relevant script:

```text
scripts/ensemble/generate_softvote_ensemble.py
```

Example final soft-vote weights:

```text
RoBERTa: 0.05
DeBERTa-base: 0.45
Elron: 0.50
```

### Step 7: Validate submission format

Before upload, check:

1. row count equals the test set row count
2. columns are exactly `row_id,LABEL`
3. labels are only `0` or `1`
4. `row_id` order matches `test_no_answer_2022.csv`

## 12. Final Private Leaderboard Result

The final leaderboard used the best private score among the selected submissions. My final private score was:

```text
0.79796
```

This score came from:

```text
candidate_day5_formal_3way_stacking_elron_kfold.csv
```

Final standing:

```text
Rank 20 / 32 shown teams
```

The hedge submission, `candidate_final_softvote_r05_d45_e50_oofopt.csv`, had a private score of `0.79769`, which was only `0.00027` below the primary stacking model. This confirms that the final hedge was meaningful even though the stacking model remained the best final submission.

Final conclusion:

- The decisive improvement came from adding and fine-tuning the sentiment-specialized Elron DeBERTa-v3-large model.
- OOF stacking achieved the best final score.
- OOF-optimized soft-vote was a strong method-diverse hedge and performed very close to stacking on the private leaderboard.
