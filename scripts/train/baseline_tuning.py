#!/usr/bin/env python3
"""Tune sparse-text baselines and export best-model submission/report."""

from __future__ import annotations

import argparse
import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:])")
MULTI_SPACE_RE = re.compile(r"\s{2,}")


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    no_space_before_punct = SPACE_BEFORE_PUNCT_RE.sub(r"\1", lowered)
    single_spaced = MULTI_SPACE_RE.sub(" ", no_space_before_punct)
    return single_spaced


def maybe_normalize(texts: Sequence[str], enable: bool) -> List[str]:
    if not enable:
        return [str(t) for t in texts]
    return [normalize_text(str(t)) for t in texts]


def build_pipeline(config: Dict[str, object], seed: int) -> Pipeline:
    features = FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    ngram_range=config["word_ngram"],  # type: ignore[arg-type]
                    min_df=config["word_min_df"],  # type: ignore[arg-type]
                    max_df=0.98,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=config["char_ngram"],  # type: ignore[arg-type]
                    min_df=config["char_min_df"],  # type: ignore[arg-type]
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    if config["model"] == "logreg":
        clf = LogisticRegression(
            C=config["C"],  # type: ignore[arg-type]
            solver="liblinear",
            max_iter=4000,
            random_state=seed,
        )
    else:
        clf = LinearSVC(
            C=config["C"],  # type: ignore[arg-type]
            random_state=seed,
        )

    return Pipeline([("features", features), ("clf", clf)])


@dataclass
class TrialResult:
    trial_id: str
    config: Dict[str, object]
    fold_accuracies: List[float]
    fold_f1s: List[float]
    mean_accuracy: float
    std_accuracy: float
    mean_f1: float


def generate_search_space() -> List[Dict[str, object]]:
    space: List[Dict[str, object]] = []
    model_choices = ["logreg", "linearsvc"]
    normalize_choices = [False, True]
    word_ngrams = [(1, 1), (1, 2)]
    char_ngrams = [(3, 5), (3, 6)]
    c_values = [1.0, 3.0]
    min_df_choices = [1, 2]

    for model, normalize, wng, cng, c, min_df in itertools.product(
        model_choices, normalize_choices, word_ngrams, char_ngrams, c_values, min_df_choices
    ):
        space.append(
            {
                "model": model,
                "normalize": normalize,
                "word_ngram": wng,
                "char_ngram": cng,
                "word_min_df": min_df,
                "char_min_df": min_df,
                "C": c,
            }
        )
    return space


def evaluate_trial(
    trial_id: str,
    config: Dict[str, object],
    texts: Sequence[str],
    labels: np.ndarray,
    splitter: StratifiedKFold,
    seed: int,
) -> TrialResult:
    fold_accuracies: List[float] = []
    fold_f1s: List[float] = []
    processed_texts = maybe_normalize(texts, bool(config["normalize"]))

    for tr_idx, va_idx in splitter.split(processed_texts, labels):
        x_train = [processed_texts[i] for i in tr_idx]
        y_train = labels[tr_idx]
        x_valid = [processed_texts[i] for i in va_idx]
        y_valid = labels[va_idx]

        model = build_pipeline(config, seed)
        model.fit(x_train, y_train)
        pred = model.predict(x_valid)

        fold_accuracies.append(float(accuracy_score(y_valid, pred)))
        fold_f1s.append(float(f1_score(y_valid, pred)))

    return TrialResult(
        trial_id=trial_id,
        config=config,
        fold_accuracies=fold_accuracies,
        fold_f1s=fold_f1s,
        mean_accuracy=float(np.mean(fold_accuracies)),
        std_accuracy=float(np.std(fold_accuracies)),
        mean_f1=float(np.mean(fold_f1s)),
    )


def config_to_str(config: Dict[str, object]) -> str:
    return (
        f"model={config['model']}, normalize={config['normalize']}, "
        f"word_ngram={config['word_ngram']}, char_ngram={config['char_ngram']}, "
        f"min_df={config['word_min_df']}, C={config['C']}"
    )


def format_report(
    results: List[TrialResult],
    best: TrialResult,
    baseline_acc: float,
    report_path: Path,
    submission_path: Path,
    seed: int,
) -> str:
    lines: List[str] = []
    lines.append("# Baseline Tuning Report")
    lines.append("")
    lines.append("## 1) Search Setup")
    lines.append("")
    lines.append("- Validation: `StratifiedKFold(n_splits=5, shuffle=True)`")
    lines.append(f"- Random seed: `{seed}`")
    lines.append(f"- Trial count: `{len(results)}`")
    lines.append("- Metrics: primary=`accuracy`, secondary=`f1`")
    lines.append("- Models compared: `LogisticRegression`, `LinearSVC`")
    lines.append("- Text preprocess flag: `normalize=False/True`")
    lines.append("")
    lines.append("## 2) Ranked Results (Top 15)")
    lines.append("")
    lines.append("| Rank | Trial | Mean Acc | Std Acc | Mean F1 | Config |")
    lines.append("|---:|---|---:|---:|---:|---|")
    ranked = sorted(results, key=lambda r: (r.mean_accuracy, r.mean_f1), reverse=True)
    for i, row in enumerate(ranked[:15], start=1):
        lines.append(
            f"| {i} | `{row.trial_id}` | {row.mean_accuracy:.4f} | {row.std_accuracy:.4f} | "
            f"{row.mean_f1:.4f} | `{config_to_str(row.config)}` |"
        )
    lines.append("")
    lines.append("## 3) Selected Best Configuration")
    lines.append("")
    lines.append(f"- Best trial: `{best.trial_id}`")
    lines.append(f"- Config: `{config_to_str(best.config)}`")
    lines.append(f"- Mean CV Accuracy: `{best.mean_accuracy:.4f}`")
    lines.append(f"- Mean CV F1: `{best.mean_f1:.4f}`")
    lines.append(f"- Accuracy gain vs previous baseline (`0.6825`): `{best.mean_accuracy - baseline_acc:+.4f}`")
    lines.append("- Fold accuracies: " + ", ".join(f"`{x:.4f}`" for x in best.fold_accuracies))
    lines.append("")
    lines.append("## 4) Output Artifacts")
    lines.append("")
    lines.append(f"- Report: `{report_path.as_posix()}`")
    lines.append(f"- Submission: `{submission_path.as_posix()}`")
    lines.append("")
    lines.append("## 5) Next Iteration Ideas")
    lines.append("")
    lines.append("1. Expand `C` search around the best model family (log-scale grid).")
    lines.append("2. Add a normalization variant for contraction recovery (`can't`, `i'm`) before vectorization.")
    lines.append("3. Evaluate weighted ensembling of top-3 linear models on out-of-fold logits/margins.")
    lines.append("")
    lines.append("---")
    lines.append("Generated by `python scripts/train/baseline_tuning.py`.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune baseline and produce v2 submission/report.")
    parser.add_argument("--train-path", default="dataset/train_2022.csv")
    parser.add_argument("--test-path", default="dataset/test_no_answer_2022.csv")
    parser.add_argument("--report-output", default="reports/experiments/baseline_tuning_report.md")
    parser.add_argument("--submission-output", default="submissions/baseline_v2_submission.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(args.test_path, encoding="utf-8-sig")

    texts = train_df["TEXT"].astype(str).tolist()
    labels = train_df["LABEL"].astype(int).to_numpy()
    test_texts_raw = test_df["TEXT"].astype(str).tolist()

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    search_space = generate_search_space()
    results: List[TrialResult] = []

    for idx, config in enumerate(search_space, start=1):
        trial_id = f"T{idx:03d}"
        trial = evaluate_trial(trial_id, config, texts, labels, splitter, args.seed)
        results.append(trial)
        print(f"{trial_id}: acc={trial.mean_accuracy:.4f}, f1={trial.mean_f1:.4f} | {config_to_str(config)}")

    ranked = sorted(results, key=lambda r: (r.mean_accuracy, r.mean_f1), reverse=True)
    best = ranked[0]

    final_model = build_pipeline(best.config, args.seed)
    processed_train = maybe_normalize(texts, bool(best.config["normalize"]))
    processed_test = maybe_normalize(test_texts_raw, bool(best.config["normalize"]))
    final_model.fit(processed_train, labels)
    test_pred = final_model.predict(processed_test).astype(int)

    submission_output = Path(args.submission_output)
    submission_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": test_df["row_id"].astype(int), "LABEL": test_pred}).to_csv(submission_output, index=False)

    report_output = Path(args.report_output)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_text = format_report(
        results=results,
        best=best,
        baseline_acc=0.6825,
        report_path=report_output,
        submission_path=submission_output,
        seed=args.seed,
    )
    report_output.write_text(report_text + "\n", encoding="utf-8")

    print(f"Best trial: {best.trial_id}")
    print(f"Best acc: {best.mean_accuracy:.4f}")
    print(f"Report: {report_output.as_posix()}")
    print(f"Submission: {submission_output.as_posix()}")


if __name__ == "__main__":
    main()
