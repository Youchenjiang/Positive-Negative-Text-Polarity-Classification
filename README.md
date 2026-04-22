# Positive-Negative-Text-Polarity-Classification

This repository now includes a minimal end-to-end Kaggle pipeline in `/home/runner/work/Positive-Negative-Text-Polarity-Classification/Positive-Negative-Text-Polarity-Classification/pipeline.py` that matches the four-stage implementation blueprint:

1. **Data cleaning**
   - Repairs broken contractions like `can t -> can't`
   - Removes noisy tokens such as `num_extend`
2. **Dataset preparation & tokenization**
   - Uses `AutoTokenizer` (default: `roberta-base`)
   - Converts text to token IDs and attention masks with configurable `max_length`
3. **Fine-tuning & threshold optimization**
   - Uses Hugging Face `Trainer`
   - Searches probability thresholds on validation data to maximize accuracy
4. **Inference & submission generation**
   - Writes Kaggle-required CSV format with header `row_id,LABEL`
   - Ensures `row_id` is zero-indexed and aligned to test-row order

## Usage

```bash
python /home/runner/work/Positive-Negative-Text-Polarity-Classification/Positive-Negative-Text-Polarity-Classification/pipeline.py \
  --train-csv /path/to/train_2022.csv \
  --test-csv /path/to/test_no_answer_2022.csv \
  --output-csv /path/to/submission.csv
```

## Quick validation

```bash
python -m unittest discover -s /home/runner/work/Positive-Negative-Text-Polarity-Classification/Positive-Negative-Text-Polarity-Classification/tests -q
```
