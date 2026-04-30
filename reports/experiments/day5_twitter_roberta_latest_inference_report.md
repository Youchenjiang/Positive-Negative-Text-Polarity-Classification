# HF Sentiment Inference Report

## Model
- model: `cardiffnlp/twitter-roberta-base-sentiment-latest`
- device: `cuda`
- labels: `{0: 'negative', 1: 'neutral', 2: 'positive'}`
- positive mask: `[False, False, True]`

## Train Metrics (proxy)
- accuracy: 0.723500
- f1: 0.658431
- logloss: 0.723698

## Outputs
- train prob: `reports/artifacts/twitter_roberta_latest_train_prob_day5.csv`
- test prob: `reports/artifacts/test_prob_twitter_roberta_latest_day5.csv`
- submission: `submission_candidates/day5_queue/candidate_day5_upside_twitter_roberta_latest_zeroft.csv`
- submission label counts: {0: 7782, 1: 3218}
