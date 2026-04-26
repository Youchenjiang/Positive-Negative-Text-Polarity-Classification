#!/usr/bin/env python3
"""Train and evaluate a reproducible baseline for polarity classification."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:])")
MULTI_SPACE_RE = re.compile(r"\s{2,}")


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    no_space_before_punct = SPACE_BEFORE_PUNCT_RE.sub(r"\1", lowered)
    single_spaced = MULTI_SPACE_RE.sub(" ", no_space_before_punct)
    return single_spaced


def build_pipeline(random_state: int) -> Pipeline:
    features = FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.98,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    clf = LogisticRegression(
        C=3.0,
        solver="liblinear",
        max_iter=3000,
        random_state=random_state,
    )

    return Pipeline([("features", features), ("clf", clf)])


@dataclass
class FoldResult:
    fold: int
    accuracy: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int


def collect_hard_examples(
    texts: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    limit: int = 10,
) -> List[Dict[str, object]]:
    mis_idx = np.where(y_true != y_pred)[0]
    examples: List[Tuple[float, int]] = []
    for idx in mis_idx:
        true_label = int(y_true[idx])
        prob = float(y_prob[idx])
        confidence = prob if y_pred[idx] == 1 else (1.0 - prob)
        examples.append((confidence, int(idx)))

    examples.sort(reverse=True)
    sampled = []
    for confidence, idx in examples[:limit]:
        sampled.append(
            {
                "text": texts[idx],
                "true_label": int(y_true[idx]),
                "pred_label": int(y_pred[idx]),
                "pred_positive_prob": float(y_prob[idx]),
                "model_confidence": confidence,
            }
        )
    return sampled


def format_report(
    train_path: Path,
    test_path: Path,
    submission_path: Path,
    fold_results: List[FoldResult],
    cv_accuracy: float,
    cv_f1: float,
    full_cm: np.ndarray,
    hard_examples: List[Dict[str, object]],
    config: Dict[str, object],
) -> str:
    tn, fp, fn, tp = full_cm.ravel()
    lines: List[str] = []
    lines.append("# Baseline Model Report")
    lines.append("")
    lines.append("## 1) Experiment Setup")
    lines.append("")
    lines.append(f"- Train file: `{train_path.as_posix()}`")
    lines.append(f"- Test file: `{test_path.as_posix()}`")
    lines.append("- Model: `word+char TF-IDF` + `LogisticRegression`")
    lines.append("- Validation: `StratifiedKFold(n_splits=5, shuffle=True)`")
    lines.append(f"- Random seed: `{config['seed']}`")
    lines.append("- Text normalization: lowercase, collapse multi-space, remove spaces before punctuation")
    lines.append("")
    lines.append("## 2) Cross-Validation Metrics")
    lines.append("")
    lines.append("| Fold | Accuracy | F1 | TN | FP | FN | TP |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for row in fold_results:
        lines.append(
            f"| {row.fold} | {row.accuracy:.4f} | {row.f1:.4f} | {row.tn} | {row.fp} | {row.fn} | {row.tp} |"
        )
    lines.append(f"| **Mean** | **{cv_accuracy:.4f}** | **{cv_f1:.4f}** | **{tn}** | **{fp}** | **{fn}** | **{tp}** |")
    lines.append("")
    lines.append("## 3) Error Pattern Snapshot")
    lines.append("")
    lines.append("- Aggregated confusion matrix (OOF):")
    lines.append(f"  - True Negative: `{tn}`")
    lines.append(f"  - False Positive: `{fp}`")
    lines.append(f"  - False Negative: `{fn}`")
    lines.append(f"  - True Positive: `{tp}`")
    lines.append("- Hard misclassified examples (high-confidence but wrong):")
    for i, ex in enumerate(hard_examples, start=1):
        text = str(ex["text"]).replace("\n", " ").strip()
        if len(text) > 140:
            text = text[:137] + "..."
        lines.append(
            f"  {i}. true={ex['true_label']}, pred={ex['pred_label']}, "
            f"p(positive)={ex['pred_positive_prob']:.3f}, conf={ex['model_confidence']:.3f} | `{text}`"
        )
    lines.append("")
    lines.append("## 4) Submission Output")
    lines.append("")
    lines.append(f"- File generated: `{submission_path.as_posix()}`")
    lines.append("- Columns: `row_id`, `LABEL`")
    lines.append("- Note: labels are hard predictions (`0`/`1`) from the full-train fitted model.")
    lines.append("")
    lines.append("## 5) Suggested Next Steps")
    lines.append("")
    lines.append("1. Tune `C`, word/char `ngram_range`, and `min_df` by repeated CV.")
    lines.append("2. Add ablations for normalization choices (`raw` vs `normalized`) and compare fold deltas.")
    lines.append("3. Inspect false negatives with contrast words (`but`, `though`, `however`) and negation forms.")
    lines.append("4. Try linear SVM (`LinearSVC`) as a second strong sparse-text baseline.")
    lines.append("")
    lines.append("---")
    lines.append("Generated by `python scripts/train/baseline.py`.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline and generate submission/report.")
    parser.add_argument("--train-path", default="dataset/train_2022.csv")
    parser.add_argument("--test-path", default="dataset/test_no_answer_2022.csv")
    parser.add_argument("--submission-output", default="submissions/baseline_submission.csv")
    parser.add_argument("--report-output", default="reports/experiments/baseline_report.md")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_path = Path(args.train_path)
    test_path = Path(args.test_path)
    submission_output = Path(args.submission_output)
    report_output = Path(args.report_output)

    train_df = pd.read_csv(train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(test_path, encoding="utf-8-sig")

    train_texts = train_df["TEXT"].astype(str).map(normalize_text).tolist()
    train_y = train_df["LABEL"].astype(int).to_numpy()
    test_texts = test_df["TEXT"].astype(str).map(normalize_text).tolist()

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    oof_pred = np.zeros(len(train_df), dtype=int)
    oof_prob = np.zeros(len(train_df), dtype=float)
    fold_results: List[FoldResult] = []

    for fold, (tr_idx, va_idx) in enumerate(splitter.split(train_texts, train_y), start=1):
        x_train = [train_texts[i] for i in tr_idx]
        y_train = train_y[tr_idx]
        x_valid = [train_texts[i] for i in va_idx]
        y_valid = train_y[va_idx]

        model = build_pipeline(args.seed)
        model.fit(x_train, y_train)

        valid_pred = model.predict(x_valid)
        valid_prob = model.predict_proba(x_valid)[:, 1]

        oof_pred[va_idx] = valid_pred
        oof_prob[va_idx] = valid_prob

        fold_cm = confusion_matrix(y_valid, valid_pred, labels=[0, 1])
        fold_results.append(
            FoldResult(
                fold=fold,
                accuracy=float(accuracy_score(y_valid, valid_pred)),
                f1=float(f1_score(y_valid, valid_pred)),
                tn=int(fold_cm[0, 0]),
                fp=int(fold_cm[0, 1]),
                fn=int(fold_cm[1, 0]),
                tp=int(fold_cm[1, 1]),
            )
        )

    cv_accuracy = float(accuracy_score(train_y, oof_pred))
    cv_f1 = float(f1_score(train_y, oof_pred))
    full_cm = confusion_matrix(train_y, oof_pred, labels=[0, 1])
    hard_examples = collect_hard_examples(train_texts, train_y, oof_pred, oof_prob, limit=10)

    final_model = build_pipeline(args.seed)
    final_model.fit(train_texts, train_y)
    test_pred = final_model.predict(test_texts)

    submission_output.parent.mkdir(parents=True, exist_ok=True)
    submission_df = pd.DataFrame({"row_id": test_df["row_id"].astype(int), "LABEL": test_pred.astype(int)})
    submission_df.to_csv(submission_output, index=False)

    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_content = format_report(
        train_path=train_path,
        test_path=test_path,
        submission_path=submission_output,
        fold_results=fold_results,
        cv_accuracy=cv_accuracy,
        cv_f1=cv_f1,
        full_cm=full_cm,
        hard_examples=hard_examples,
        config={"seed": args.seed},
    )
    report_output.write_text(report_content + "\n", encoding="utf-8")

    print(f"OOF Accuracy: {cv_accuracy:.4f}")
    print(f"OOF F1: {cv_f1:.4f}")
    print(f"Report: {report_output.as_posix()}")
    print(f"Submission: {submission_output.as_posix()}")


if __name__ == "__main__":
    main()
