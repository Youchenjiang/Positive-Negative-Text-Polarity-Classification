# Dataset 實際樣貌詳細分析

## 1. 檔案總覽

| 檔案 | 筆數 | 欄位 |
|---|---:|---|
| `train_2022.csv` | 2,000 | `row_id`, `TEXT`, `LABEL` |
| `test_no_answer_2022.csv` | 11,000 | `row_id`, `TEXT` |
| `sample_submission.csv` | 8 | `row_id`, `LABEL` |

重點觀察：
- `train:test` 約為 `1:5.5`，訓練集明顯較小，泛化風險較高。
- `sample_submission.csv` 只有 8 筆，僅作格式示意，**不可**用來推估真實測試筆數。

## 2. 結構完整性檢查（Schema + row_id）

### `train_2022.csv`
- `row_id` 範圍：`0 ~ 1999`
- 唯一值：`2000`（無重複）
- 缺漏：`0`（區間內連續）

### `test_no_answer_2022.csv`
- `row_id` 範圍：`0 ~ 10999`
- 唯一值：`11000`（無重複）
- 缺漏：`0`（區間內連續）

### `sample_submission.csv`
- 欄位正確：`row_id`, `LABEL`
- 只有 `8` 筆，`row_id` 為 `0~7`
- 與測試集（11,000 筆）筆數不一致屬正常，因為此檔案為範例模板

## 3. 標籤分布（Train）

`train_2022.csv`：
- `LABEL=0`：`1000`（50%）
- `LABEL=1`：`1000`（50%）

解讀：
- 類別分布完全平衡，不需優先做 class weighting。
- 驗證切分建議仍採 `Stratified`（避免偶然偏移）。

## 4. 文字欄位品質檢查

## `train_2022.csv`（TEXT）
- 空字串/空白字串：`0`
- 非 ASCII 字元：`0`
- 唯一文本數：`2000`（無重複文本）
- 重複文本群組：`0`
- 同文異標（同句不同 label）：`0`

### `test_no_answer_2022.csv`（TEXT）
- 空字串/空白字串：`0`
- 非 ASCII 字元：`0`
- 唯一文本數：`10999`
- 重複文本群組：`1`
- 重複內容位置：`row_id = 5684, 7658`
- 重複句子內容：`while i was making cookie dough it turned off .`

解讀：
- 資料整體乾淨，沒有空值與 encoding 問題。
- 測試集有極少量重複句，屬常見現象；推論階段可選擇是否做快取（同句同預測）。

## 5. 文字長度分布

### Train (`TEXT`)
- 字元長度：min `5` / P25 `51` / median `65` / P75 `99` / P95 `169` / max `254` / mean `80.05`
- 詞數長度：min `1` / P25 `11` / median `13` / P75 `18` / P95 `31` / max `48` / mean `15.56`

### Test (`TEXT`)
- 字元長度：min `27` / P25 `55` / median `69` / P75 `85` / P95 `104` / max `138` / mean `70.75`
- 詞數長度：min `8` / P25 `12` / median `15` / P75 `18` / P95 `21` / max `31` / mean `14.89`

解讀：
- Train 句長分布比 Test 更「寬」，長尾較明顯（train max 254 > test max 138）。
- 兩者中位詞數接近（13 vs 15），屬短文本分類情境，適合 TF-IDF + 線性模型起手。

## 6. Train/Test 內容重疊

- Train 唯一文本數：`2000`
- Test 唯一文本數：`10999`
- Train/Test 唯一文本重疊：`0`

解讀：
- 無可見文字重疊，資料洩漏風險低。
- 模型必須依語言模式泛化，不能倚賴記憶重複樣本。

## 7. 詞彙與語料特徵

### 訓練集詞彙量
- `vocab size = 6099`（以簡單 tokenization 計算）

### 常見詞（整體）
前幾名高頻詞包含：`the`, `a`, `and`, `it`, `of`, `to`, `i`, `is`, `this`, `in` ...

### 較偏正向的指標詞（文件比例差）
代表性詞：`love`, `great`, `works`, `use`, `easy`, `perfect`, `best`, `clean`

### 較偏負向的指標詞（文件比例差）
代表性詞：`too`, `n't`, `bad`, `product`, `off`, `hard`, `nothing`, `same`

解讀：
- 資料同時含電影評論與商品評論語域（例如 `film`, `movie`, `product`, `phone`）。
- 否定形式（如 `n't`）對負向判斷有實質訊號。

## 8. 前處理痕跡（semi-processed）證據

以下現象在資料內很常見：
- 雙空白（double space）
  - train: `209`
  - test: `4320`
- 標點前空白（space before punctuation）
  - train: `1980`
  - test: `10875`
- 片段化縮寫（如 `i m`）
  - train: `16`
  - test: `229`

解讀：
- 題目所述「semi-processed」在統計上成立。
- 這些格式噪音會影響 token 邊界，建議前處理需一致且可重現。

## 9. 範例抽樣（前 3 筆）

### Train
1. `row_id=0`, `LABEL=0`  
   `director dirk shafer and co-writer greg hinton ride the dubious divide where gay porn reaches for serious drama .`
2. `row_id=1`, `LABEL=1`  
   `a charming , quirky and leisurely paced scottish comedy -- except with an outrageous central gimmick that could have been a reject from monty python 's meaning of life .`
3. `row_id=2`, `LABEL=1`  
   `the price was good ,  and came quickly though my prime membership .`

### Test
1. `row_id=0`  
   `good to know if you can t find these elsewhere .`
2. `row_id=1`  
   `love it !  the grill plates come out and pop in the dishwasher ,  which is fantastic .`
3. `row_id=2`  
   `i m convinced this was a poorly executed refurbished unit as small repairs could be seen in many pieces .`

## 10. 對建模的直接建議（依資料現況）

1. **Baseline 優先**：`word + char n-gram TF-IDF` + `Logistic Regression`（或 Linear SVM）。
2. **正規化策略**：可先做「多空白壓縮 + 標點空白標準化」，再做 lowercasing；保留否定詞訊號。
3. **避免過度清理**：不建議太早做 aggressive stemming/lemmatization，先觀察驗證分數變化。
4. **驗證設計**：Stratified K-fold（例如 5-fold）並固定 random seed。
5. **提交檢查**：最終 submission 必須 11,000 筆，欄位為 `row_id,LABEL`，`LABEL` 僅 0/1。

---

本文件為「實際 CSV 內容統計」結果，非僅題目敘述整理。
