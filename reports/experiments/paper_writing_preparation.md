# Paper Writing Preparation

## Working Title

From Sparse Baselines to Task-Specialized Transformer Stacking for Ambiguous Binary Text Polarity Classification

中文可用標題：
以任務特化 Transformer 與 OOF Stacking 改善模糊二元文字極性分類

## Core Thesis

本研究的主軸不是暴力嘗試模型，而是逐步回答一個問題：

> 在訓練資料少、測試資料大、且正負向語意邊界模糊的文字極性分類任務中，如何透過可驗證的模型演進提升泛化能力？

最終論點：

1. Sparse baseline 能建立穩定下限，但不足以處理模糊語意。
2. 單一 Transformer 明顯優於 sparse baseline，但仍受模型視角限制。
3. RoBERTa + DeBERTa 的雙模型融合證明跨架構訊號有價值，但提升有限。
4. 加入經 5-fold fine-tune 的情緒任務特化 Elron DeBERTa-v3-large 後，模型池取得真正缺失的 sentiment prior。
5. OOF logistic stacking 比固定權重 soft-vote 更能利用三模型互補性。

## Research Questions

1. 傳統 TF-IDF + linear model 是否能作為此任務的合理 baseline？
2. Transformer 模型是否能有效改善 semi-processed、語意模糊文本的分類？
3. 多模型融合的增益來自單純平均，還是來自可學習的模型組合？
4. 任務特化第三模型是否能提供兩個通用 backbone 缺乏的情緒先驗？
5. 最終提交應如何在最高 public score 與 private hedge 之間取捨？

## Dataset and Task Framing

可在論文的資料段落強調：

- 任務為二元極性分類：`0 = negative`, `1 = positive`。
- 題目明確指出正負向定義不固定，混合情緒文本可能依整體語氣或結尾傾向標記。
- 訓練集小、測試集大，因此容易 public-LB overfit。
- 文字為 semi-processed，代表過度清理可能破壞原始語意線索。

建議論文說法：

> The main challenge is not the output format itself, but the ambiguity of polarity boundaries under limited labeled data. This motivates a staged modeling strategy that starts from interpretable baselines and gradually introduces stronger semantic priors.

## Experiment Narrative

### Stage 1: Sparse Baseline

目的：
- 建立可重現 baseline。
- 驗證 word/char n-gram 對 semi-processed text 是否有幫助。

可使用證據：
- TF-IDF + Logistic Regression baseline OOF accuracy: `0.6825`
- Context experiments best sparse setting: `0.6875`

論文結論：
- Sparse features 有基本辨識能力。
- Char n-gram 與 word n-gram 都有貢獻。
- 但此類模型不足以捕捉模糊語氣、轉折與上下文語意。

### Stage 2: Single Transformer

目的：
- 從 sparse representation 轉向 contextual representation。
- 找出第一個高品質主模型。

可使用證據：
- RoBERTa R04 local validation: `0.8375`
- Initial public anchor `candidate_01_R04.csv`: `0.75647`

論文結論：
- Transformer representation 對任務有明顯提升。
- RoBERTa 成為後續所有比較的 public anchor。

### Stage 3: Robust K-fold and Corrected Probability Artifacts

目的：
- 降低小資料集下單一 split 的不穩定性。
- 修正早期 ensemble 實作錯誤。

可使用證據：
- Broken old soft-vote public: `0.50247`
- Corrected RoBERTa seed42 public: `0.74710`
- Corrected 2-seed soft-vote public: `0.75179`

論文結論：
- 高 OOF 不等於高 public score。
- 嚴格 row alignment 與 test-prob-only ensemble 是必要工程控制。
- 這段可寫成實驗治理與錯誤修正，不應寫成模型失敗。

### Stage 4: Cross-backbone RoBERTa + DeBERTa

目的：
- 測試不同 Transformer backbone 是否能提供互補訊號。

可使用證據：
- DeBERTa-base OOF accuracy: `0.8160`
- RoBERTa + DeBERTa equal/weighted soft-vote public:
  - equal-weight: `0.75399`
  - 0.7/0.3: `0.75399`
  - 0.8/0.2: `0.75151`
- Two-model OOF stacking public: `0.75564`

論文結論：
- 兩模型融合有一定價值，但仍未超越原始 anchor。
- 固定權重 soft-vote 的邊際效益下降。
- OOF stacking 優於單純權重調整，但受限於模型池資訊量。

### Stage 5: Third-model Formalization

目的：
- 在兩模型融合接近瓶頸後，引入任務特化 sentiment model。
- 避免 zero-shot 直接上傳，改為正式 5-fold fine-tune，讓第三模型與前兩者同規格。

可使用證據：
- Zero-shot Elron train proxy accuracy: `0.7750`
- Zero-shot Elron train proxy F1: `0.7372`
- Zero-shot Elron train proxy logloss: `0.5758`
- Zero-shot Elron test label counts: `{0: 7368, 1: 3632}`
- Early ArchB 3-model stacking OOF accuracy/F1 before formal K-fold branch: `0.8375` / `0.8361`
- Formal fine-tuned Elron OOF accuracy: `0.8635`
- Formal fine-tuned Elron OOF F1: `0.8634`

論文結論：
- 第三模型不是任意加入，而是針對任務需求引入 sentiment-specialized prior。
- Fine-tuning 是必要步驟，因為 zero-shot 只提供探索訊號；早期 ArchB stacking 也顯示，若第三分支尚未 formal K-fold 化，三模型融合仍不足以形成最後突破。

### Stage 6: Three-model Fusion and Final Selection

目的：
- 比較 learned stacking 與 fixed-weight soft-vote 在三模型池上的差異。
- 決定 final primary 與 hedge。

Public/private leaderboard evidence:

| Candidate | Method | Public Score | Private Score | Role |
|---|---|---:|---:|---|
| `candidate_01_R04.csv` | RoBERTa single anchor | `0.75647` | `0.76648` | old anchor |
| `candidate_day4_upside_roberta_deberta_oof_stacking_v1.csv` | 2-model stacking | `0.75564` | `0.76824` | pre-third-model best fusion |
| `candidate_day5_formal_softvote_r50_d20_e30.csv` | 3-model conservative soft-vote | `0.77548` | `0.78819` | third-model evidence |
| `candidate_day5_formal_3way_stacking_elron_kfold.csv` | 3-model OOF stacking | `0.78925` | `0.79796` | primary final |
| `candidate_final_3way_stacking_c03_elron_kfold.csv` | regularized 3-model stacking | `0.78815` | `0.79728` | same-family probe |
| `candidate_final_softvote_r05_d45_e50_oofopt.csv` | OOF-optimized 3-model soft-vote | `0.78760` | `0.79769` | final hedge |

Local OOF comparison:

| Method | OOF Accuracy | OOF F1 |
|---|---:|---:|
| RoBERTa | `0.8255` | `0.8282` |
| DeBERTa-base | `0.8160` | `0.8180` |
| Elron fine-tuned | `0.8635` | `0.8634` |
| Soft-vote 50/20/30 | `0.8545` | `0.8552` |
| Stacking C=1.0 | `0.8670` | `0.8670` |
| Stacking C=0.3 | `0.8675` | `0.8674` |
| OOF-optimized soft-vote 05/45/50 | `0.8690` | `0.8686` |

Final selected pair:

1. Primary: `candidate_day5_formal_3way_stacking_elron_kfold.csv`
2. Hedge: `candidate_final_softvote_r05_d45_e50_oofopt.csv`

Selection rationale:

- The primary candidate has the best public score.
- The C=0.3 stacking variant is too correlated with the primary stacking family.
- The optimized soft-vote is only slightly lower on public LB but uses a different fusion rule, making it the better private hedge.
- The private leaderboard confirmed this hedge logic: optimized soft-vote (`0.79769`) was slightly better than the C=0.3 stacking variant (`0.79728`), while the original three-model stacking candidate remained the best final model (`0.79796`).

## Claims Supported by Evidence

Strong claims:

1. Adding a fine-tuned sentiment-specialized third model produced the largest performance jump.
2. Three-model methods consistently outperformed the pre-third-model anchor.
3. OOF stacking best exploited the expanded model pool on public LB.
4. Fixed-weight soft-vote still improved substantially after adding the third model, proving that the gain was not only a stacking artifact.

Careful claims:

1. Public leaderboard was used as external feedback, but not as the only basis for model selection.
2. The exact optimal weights may be split-dependent; therefore, the final hedge used method diversity instead of only public-score maximization.
3. The private result supported the public trend for the top models, but the small gap between stacking and soft-vote shows that final fusion method selection still has uncertainty.

Claims to avoid:

1. Do not claim the model reaches the theoretical optimum.
2. Do not claim OOF always predicts public/private performance.
3. Do not claim DeBERTa-base alone was stronger than RoBERTa; its value was mainly complementary.
4. Do not frame the third model as a random larger model; frame it as task-specialized sentiment prior.

## Suggested Paper Structure

1. Introduction
   - Task and ambiguity.
   - Small train / large test challenge.
   - Need for staged modeling and robust validation.

2. Dataset Analysis
   - Label balance.
   - Semi-processed text.
   - Ambiguous polarity examples and implications.

3. Methodology
   - Sparse baseline.
   - Transformer fine-tuning.
   - K-fold OOF artifact generation.
   - Soft-vote and OOF stacking.
   - Third-model formalization.

4. Experiments
   - Baseline experiments.
   - RoBERTa focused experiments.
   - Cross-backbone fusion.
   - Third-model experiments.
   - Final selection.

5. Results and Discussion
   - Public score progression.
   - OOF vs public comparison.
   - Why third model mattered.
   - Why final hedge was soft-vote.

6. Conclusion
   - Main finding.
   - Limitations.
   - Private leaderboard result after release.

## Draft Abstract

This study investigates binary text polarity classification under limited labeled data and ambiguous sentiment boundaries. We first establish reproducible sparse baselines using TF-IDF and linear classifiers, then move to Transformer-based models with stratified K-fold validation. Early results show that RoBERTa provides a strong single-model anchor, while adding DeBERTa-base gives limited but useful complementary signal. However, two-model soft-voting and stacking remain close to the original anchor, indicating that the model pool lacks task-specific sentiment information. We therefore introduce a sentiment-specialized `Elron/deberta-v3-large-sentiment` checkpoint and fine-tune it with the same 5-fold protocol. The resulting third backbone substantially improves both local OOF performance and public leaderboard score. Finally, OOF logistic stacking achieves the best public score, while an OOF-optimized soft-vote is selected as a method-diverse hedge for private evaluation.

## Private Score Update

The private leaderboard was released after the competition ended. The selected primary stacking candidate scored `0.79796`, and the selected OOF-optimized soft-vote hedge scored `0.79769`. The final leaderboard score was therefore `0.79796`, corresponding to rank `20` in the displayed final standings.

The public/private trend was consistent for the strongest candidates: the Day5 formal three-model stacking model had both the best public score and the best private score. At the same time, the optimized soft-vote hedge was extremely close on private score, which supports the decision to use a method-diverse second selected submission rather than selecting two highly correlated stacking variants.

Final paragraph candidate:

> The private leaderboard confirmed that the main performance gain came from the fine-tuned sentiment-specialized third backbone. The best final score was achieved by OOF logistic stacking over RoBERTa, DeBERTa-base, and Elron DeBERTa-v3-large sentiment probabilities. The optimized soft-vote hedge performed almost identically on private data, indicating that the expanded three-model pool was robust, while stacking remained the strongest single final submission.
