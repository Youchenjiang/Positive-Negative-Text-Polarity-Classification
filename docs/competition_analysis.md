# Positive/Negative: Text Polarity Classification 26 題目分析

## 1) 競賽目標
- 任務：將每段文字分類為 `positive (1)` 或 `negative (0)`。
- 題目強調「正負向界線不固定」，標註依語意整體傾向判斷，而非單一詞彙。
- 例句顯示：一句話可同時含負面與正面片段，若結尾或整體語氣偏正，仍可能標為正類。

## 2) 評分方式
- 指標：`Categorization Accuracy`（分類正確率）。
- 公式：正確預測數 / 全部預測數。
- 範例：真值 `[1,1,0,1,1]`、預測 `[1,0,0,1,1]`，Accuracy = `4/5 = 0.8`。

## 3) 資料集與檔案結構
- 檔案共有 3 個（CSV）：
  - `train_2022.csv`：含文字與標籤，用於訓練。
  - `test_no_answer_2022.csv`：無標籤測試資料，用於推論。
  - `sample_submission.csv`：提交格式範例。
- 補充重點：
  - `row_id` 為 **zero-indexed**。
  - 文字來源多元且脫離上下文（out-of-context）。
  - 文字為「semi-processed」，前處理可能比一般情境更難。
  - 競賽說明允許對訓練集進行有助於建模的處理與操作。

## 4) 提交格式要求
- 欄位必須只有兩欄：`row_id`, `LABEL`。
- `LABEL` 僅允許：
  - `0` = negative
  - `1` = positive
- `row_id` 必須與測試集順序完全一致。
- 範例：

```csv
row_id,LABEL
0,1
1,1
2,1
3,0
4,1
```

## 5) 問題特性與建模挑戰
- **標註邊界模糊**：正負向不是硬規則，語境與語氣收尾很重要。
- **小訓練集 vs 大測試集**：容易過擬合，泛化能力是核心。
- **半處理文字**：可能包含不規則符號、縮寫、片段化語句，前處理策略需保守且可驗證。

## 6) 建議實作策略（可直接落地）
1. **建立穩定 baseline**
   - 先做可重現流程：資料讀取、清理、切分、訓練、驗證、輸出提交檔。
   - 初版可用 TF-IDF + 線性模型（Logistic Regression / Linear SVM）快速產生可比較基準。
2. **強化驗證可靠度**
   - 使用 stratified split 或 K-fold（保持標籤比例）。
   - 固定 random seed，紀錄每次實驗參數與分數。
3. **前處理採「小步迭代」**
   - 逐步測試 lowercasing、標點規則、停用詞、n-gram（word + char）等。
   - 每次僅改 1-2 個因子，避免無法判斷貢獻來源。
4. **處理模糊語氣**
   - 針對轉折詞（如 but/however）與否定詞（not/never）觀察錯誤案例。
   - 可加入字元 n-gram 提升對拼寫變體與片段語句的魯棒性。
5. **提交前檢查**
   - 檢查欄位名稱、列數、`row_id` 排序、`LABEL` 值域是否僅 0/1。
   - 以 `sample_submission.csv` 做格式對照，避免格式錯誤導致無效提交。

## 7) 最小可行交付（MVP）建議
- 目標：先保證「可穩定提交且可重現」。
- MVP 內容：
  - 一個訓練腳本（產生模型與驗證分數）。
  - 一個推論腳本（讀 test、輸出 submission）。
  - 一份實驗紀錄（模型、特徵、分數、備註）。
- 完成 MVP 後，再針對錯誤案例做特徵與前處理微調。

## 8) 競賽規則提醒
- 此競賽標示為個人賽（INDIVIDUAL），不允許組隊。
- 獎勵為 Kudos，不提供 Points 或 Medals。

## 9) 專案海報觀察帶來的可遷移啟發

以下為觀察專案根目錄海報後，可轉用到本題（文字極性分類）的重點。  
注意：海報多來自 `Boy or Girl` 題目（tabular），所以採「方法論轉移」而非直接照搬特徵。

1. **避免資料洩漏要制度化，不靠人工記憶**
   - 啟發：多張海報都強調 `Pipeline encapsulation` 與 fold 內處理，避免假高分。
   - 套用：文字題的清理、向量化、標準化、特徵選擇都要在訓練 fold 內 fit，再套到 valid fold。
2. **穩定性優先於單次高分**
   - 啟發：海報指出單看 CV 或單看 public 都會偏誤，應看跨指標一致性與方差。
   - 套用：除了 mean accuracy，必須追蹤 fold std、錯誤型態與提交後 public 反饋。
3. **異常/噪音資料先偵測，再決定是否剔除**
   - 啟發：有隊伍用 troll/noise score 找出明顯異常樣本，CV 有可見改善。
   - 套用：在本題可建立「疑似噪音句」規則（極短、符號異常、重複怪句）做 side ablation，不直接硬刪。
4. **模型融合與投票比單模型更可能拉開差距**
   - 啟發：多份海報都採 stacking / blending / multi-seed voting，且私榜更穩。
   - 套用：本題主線可用 `RoBERTa` 多 seed + `DeBERTa` 跨 backbone soft-vote。
5. **特徵工程要做消融驗證，不用直覺拍板**
   - 啟發：海報多以 ablation 證明哪些特徵真的有效（而非看起來合理）。
   - 套用：對 negation、contrast、tail-emphasis、normalization 都應維持單變因實驗。

### 由海報啟發的下一步實作清單
- 建立「零洩漏」實驗模板（fold 內 fit / fold 外 transform）並固定 seed。
- 在報告中新增 `穩定性欄位`：CV 均值、CV 標準差、public 分數與其差異。
- 對 top 候選建立 `safe + upside` 提交池，維持每日兩次提交策略。
- 在主線模型上做多 seed 集成，再評估是否加入 pseudo-label。
