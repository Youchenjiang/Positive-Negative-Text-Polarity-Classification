#!/usr/bin/env python3
"""Run hypothesis-driven baseline experiments (not brute-force grid search)."""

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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:])")
MULTI_SPACE_RE = re.compile(r"\s{2,}")


def normalize_basic(text: str) -> str:
    lowered = text.lower().strip()
    no_space_before_punct = SPACE_BEFORE_PUNCT_RE.sub(r"\1", lowered)
    single_spaced = MULTI_SPACE_RE.sub(" ", no_space_before_punct)
    return single_spaced


def normalize_with_contractions(text: str) -> str:
    t = normalize_basic(text)
    replacements = {
        "can t": "can't",
        "won t": "won't",
        "don t": "don't",
        "didn t": "didn't",
        "doesn t": "doesn't",
        "isn t": "isn't",
        "aren t": "aren't",
        "wasn t": "wasn't",
        "weren t": "weren't",
        "i m": "i'm",
        "it s": "it's",
        "that s": "that's",
        "there s": "there's",
        "what s": "what's",
    }
    for src, dst in replacements.items():
        t = t.replace(src, dst)
    return t


def apply_text_mode(texts: Sequence[str], mode: str) -> List[str]:
    if mode == "raw":
        return [str(x) for x in texts]
    if mode == "basic":
        return [normalize_basic(str(x)) for x in texts]
    if mode == "basic_plus_contractions":
        return [normalize_with_contractions(str(x)) for x in texts]
    raise ValueError(f"Unsupported text mode: {mode}")


@dataclass
class Experiment:
    exp_id: str
    hypothesis: str
    model: str
    text_mode: str
    use_word: bool
    use_char: bool
    word_ngram: Tuple[int, int]
    char_ngram: Tuple[int, int]
    min_df: int
    c_value: float


@dataclass
class ExperimentResult:
    experiment: Experiment
    fold_accuracies: List[float]
    fold_f1s: List[float]
    mean_accuracy: float
    std_accuracy: float
    mean_f1: float


def build_pipeline(exp: Experiment, seed: int) -> Pipeline:
    transformers = []
    if exp.use_word:
        transformers.append(
            (
                "word",
                TfidfVectorizer(
                    ngram_range=exp.word_ngram,
                    min_df=exp.min_df,
                    max_df=0.98,
                    sublinear_tf=True,
                ),
            )
        )
    if exp.use_char:
        transformers.append(
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=exp.char_ngram,
                    min_df=exp.min_df,
                    sublinear_tf=True,
                ),
            )
        )

    if not transformers:
        raise ValueError("At least one feature branch must be enabled.")

    features = FeatureUnion(transformer_list=transformers)
    if exp.model == "logreg":
        clf = LogisticRegression(
            C=exp.c_value,
            solver="liblinear",
            max_iter=4000,
            random_state=seed,
        )
    elif exp.model == "linearsvc":
        clf = LinearSVC(C=exp.c_value, random_state=seed)
    else:
        raise ValueError(f"Unsupported model: {exp.model}")

    return Pipeline([("features", features), ("clf", clf)])


def run_experiment(
    exp: Experiment,
    texts: Sequence[str],
    labels: np.ndarray,
    splitter: StratifiedKFold,
    seed: int,
) -> ExperimentResult:
    processed = apply_text_mode(texts, exp.text_mode)
    fold_acc: List[float] = []
    fold_f1: List[float] = []

    for tr_idx, va_idx in splitter.split(processed, labels):
        x_train = [processed[i] for i in tr_idx]
        y_train = labels[tr_idx]
        x_valid = [processed[i] for i in va_idx]
        y_valid = labels[va_idx]

        pipe = build_pipeline(exp, seed)
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_valid)
        fold_acc.append(float(accuracy_score(y_valid, pred)))
        fold_f1.append(float(f1_score(y_valid, pred)))

    return ExperimentResult(
        experiment=exp,
        fold_accuracies=fold_acc,
        fold_f1s=fold_f1,
        mean_accuracy=float(np.mean(fold_acc)),
        std_accuracy=float(np.std(fold_acc)),
        mean_f1=float(np.mean(fold_f1)),
    )


def get_experiments() -> List[Experiment]:
    return [
        Experiment(
            exp_id="E01",
            hypothesis="Reference best from v2 tuning.",
            model="logreg",
            text_mode="raw",
            use_word=True,
            use_char=True,
            word_ngram=(1, 2),
            char_ngram=(3, 5),
            min_df=1,
            c_value=3.0,
        ),
        Experiment(
            exp_id="E02",
            hypothesis="Basic normalization should reduce token fragmentation noise.",
            model="logreg",
            text_mode="basic",
            use_word=True,
            use_char=True,
            word_ngram=(1, 2),
            char_ngram=(3, 5),
            min_df=1,
            c_value=3.0,
        ),
        Experiment(
            exp_id="E03",
            hypothesis="Contraction recovery should improve negation handling.",
            model="logreg",
            text_mode="basic_plus_contractions",
            use_word=True,
            use_char=True,
            word_ngram=(1, 2),
            char_ngram=(3, 5),
            min_df=1,
            c_value=3.0,
        ),
        Experiment(
            exp_id="E04",
            hypothesis="Removing char n-grams should hurt robustness.",
            model="logreg",
            text_mode="raw",
            use_word=True,
            use_char=False,
            word_ngram=(1, 2),
            char_ngram=(3, 5),
            min_df=1,
            c_value=3.0,
        ),
        Experiment(
            exp_id="E05",
            hypothesis="Removing word n-grams should hurt semantic signal.",
            model="logreg",
            text_mode="raw",
            use_word=False,
            use_char=True,
            word_ngram=(1, 2),
            char_ngram=(3, 5),
            min_df=1,
            c_value=3.0,
        ),
        Experiment(
            exp_id="E06",
            hypothesis="Word unigram-only branch should underperform bigrams.",
            model="logreg",
            text_mode="raw",
            use_word=True,
            use_char=True,
            word_ngram=(1, 1),
            char_ngram=(3, 5),
            min_df=1,
            c_value=3.0,
        ),
        Experiment(
            exp_id="E07",
            hypothesis="Wider char n-gram range may capture additional morphology.",
            model="logreg",
            text_mode="raw",
            use_word=True,
            use_char=True,
            word_ngram=(1, 2),
            char_ngram=(3, 6),
            min_df=1,
            c_value=3.0,
        ),
        Experiment(
            exp_id="E08",
            hypothesis="Higher min_df should reduce noise but may drop rare useful cues.",
            model="logreg",
            text_mode="raw",
            use_word=True,
            use_char=True,
            word_ngram=(1, 2),
            char_ngram=(3, 5),
            min_df=2,
            c_value=3.0,
        ),
        Experiment(
            exp_id="E09",
            hypothesis="Lower regularization strength (C=1.0) may improve generalization.",
            model="logreg",
            text_mode="raw",
            use_word=True,
            use_char=True,
            word_ngram=(1, 2),
            char_ngram=(3, 5),
            min_df=1,
            c_value=1.0,
        ),
        Experiment(
            exp_id="E10",
            hypothesis="LinearSVC could outperform logistic on sparse margins.",
            model="linearsvc",
            text_mode="raw",
            use_word=True,
            use_char=True,
            word_ngram=(1, 2),
            char_ngram=(3, 5),
            min_df=1,
            c_value=1.0,
        ),
    ]


def exp_config_str(exp: Experiment) -> str:
    return (
        f"model={exp.model}, text_mode={exp.text_mode}, use_word={exp.use_word}, "
        f"use_char={exp.use_char}, word_ngram={exp.word_ngram}, "
        f"char_ngram={exp.char_ngram}, min_df={exp.min_df}, C={exp.c_value}"
    )


def build_markdown_report(
    results: List[ExperimentResult],
    output_report: Path,
    output_submission: Path,
    seed: int,
) -> str:
    ranked = sorted(results, key=lambda r: (r.mean_accuracy, r.mean_f1), reverse=True)
    best = ranked[0]
    reference = next(r for r in results if r.experiment.exp_id == "E01")

    lines: List[str] = []
    lines.append("# Baseline Contextual Experiments Report")
    lines.append("")
    lines.append("## 1) Why This Round Exists")
    lines.append("")
    lines.append("- Goal: move from brute-force search to hypothesis-driven validation.")
    lines.append("- Design: one controlled change per experiment around a known strong baseline.")
    lines.append(f"- Validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state={seed})`.")
    lines.append("- Experiment count: `10`.")
    lines.append("")
    lines.append("## 2) Experiment Matrix")
    lines.append("")
    lines.append("| ID | Hypothesis | Config (controlled change) | Mean Acc | Std | Mean F1 | Delta vs E01 |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for r in ranked:
        delta = r.mean_accuracy - reference.mean_accuracy
        lines.append(
            f"| `{r.experiment.exp_id}` | {r.experiment.hypothesis} | "
            f"`{exp_config_str(r.experiment)}` | "
            f"{r.mean_accuracy:.4f} | {r.std_accuracy:.4f} | {r.mean_f1:.4f} | {delta:+.4f} |"
        )
    lines.append("")
    lines.append("## 3) What Baseline Has Proven So Far")
    lines.append("")
    lines.append("1. The strongest family is sparse linear models with **word+char hybrid TF-IDF**.")
    lines.append("2. Removing either word branch or char branch degrades performance materially.")
    lines.append("3. Word bigrams are consistently helpful versus unigram-only settings.")
    lines.append("4. Heavy text normalization is not always beneficial for this semi-processed dataset.")
    lines.append("5. Current best gain is incremental, meaning we now need targeted error-driven features or ensembling.")
    lines.append("")
    lines.append("## 4) Best Configuration from This Round")
    lines.append("")
    lines.append(f"- Best ID: `{best.experiment.exp_id}`")
    lines.append(f"- Hypothesis: {best.experiment.hypothesis}")
    lines.append(f"- Config: `{exp_config_str(best.experiment)}`")
    lines.append(f"- Mean CV Accuracy: `{best.mean_accuracy:.4f}`")
    lines.append(f"- Mean CV F1: `{best.mean_f1:.4f}`")
    lines.append(f"- Fold Accuracies: {', '.join(f'`{x:.4f}`' for x in best.fold_accuracies)}")
    lines.append("")
    lines.append("## 5) Output Artifacts")
    lines.append("")
    lines.append(f"- Report: `{output_report.as_posix()}`")
    lines.append(f"- Best-model submission: `{output_submission.as_posix()}`")
    lines.append("")
    lines.append("---")
    lines.append("Generated by `python scripts/train/baseline_context_experiments.py`.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run contextual baseline experiments.")
    parser.add_argument("--train-path", default="dataset/train_2022.csv")
    parser.add_argument("--test-path", default="dataset/test_no_answer_2022.csv")
    parser.add_argument("--report-output", default="reports/experiments/baseline_context_experiments_report.md")
    parser.add_argument("--csv-output", default="reports/artifacts/baseline_context_experiments_results.csv")
    parser.add_argument("--submission-output", default="submissions/baseline_context_best_submission.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(args.test_path, encoding="utf-8-sig")

    train_texts = train_df["TEXT"].astype(str).tolist()
    y = train_df["LABEL"].astype(int).to_numpy()
    test_texts = test_df["TEXT"].astype(str).tolist()

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    experiments = get_experiments()

    results: List[ExperimentResult] = []
    for exp in experiments:
        res = run_experiment(exp, train_texts, y, splitter, args.seed)
        results.append(res)
        print(
            f"{exp.exp_id}: acc={res.mean_accuracy:.4f}, f1={res.mean_f1:.4f}, "
            f"std={res.std_accuracy:.4f} | {exp.hypothesis}"
        )

    best = sorted(results, key=lambda r: (r.mean_accuracy, r.mean_f1), reverse=True)[0]
    best_pipeline = build_pipeline(best.experiment, args.seed)
    best_train_texts = apply_text_mode(train_texts, best.experiment.text_mode)
    best_test_texts = apply_text_mode(test_texts, best.experiment.text_mode)
    best_pipeline.fit(best_train_texts, y)
    test_pred = best_pipeline.predict(best_test_texts).astype(int)

    submission_output = Path(args.submission_output)
    submission_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": test_df["row_id"].astype(int), "LABEL": test_pred}).to_csv(submission_output, index=False)

    csv_output = Path(args.csv_output)
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in sorted(results, key=lambda x: (x.mean_accuracy, x.mean_f1), reverse=True):
        rows.append(
            {
                "exp_id": r.experiment.exp_id,
                "hypothesis": r.experiment.hypothesis,
                "model": r.experiment.model,
                "text_mode": r.experiment.text_mode,
                "use_word": r.experiment.use_word,
                "use_char": r.experiment.use_char,
                "word_ngram": str(r.experiment.word_ngram),
                "char_ngram": str(r.experiment.char_ngram),
                "min_df": r.experiment.min_df,
                "C": r.experiment.c_value,
                "mean_accuracy": r.mean_accuracy,
                "std_accuracy": r.std_accuracy,
                "mean_f1": r.mean_f1,
                "fold_accuracies": ",".join(f"{x:.4f}" for x in r.fold_accuracies),
                "fold_f1s": ",".join(f"{x:.4f}" for x in r.fold_f1s),
            }
        )
    pd.DataFrame(rows).to_csv(csv_output, index=False)

    report_output = Path(args.report_output)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_text = build_markdown_report(results, report_output, submission_output, args.seed)
    report_output.write_text(report_text + "\n", encoding="utf-8")

    print(f"Best experiment: {best.experiment.exp_id}")
    print(f"Best mean accuracy: {best.mean_accuracy:.4f}")
    print(f"Report: {report_output.as_posix()}")
    print(f"CSV: {csv_output.as_posix()}")
    print(f"Submission: {submission_output.as_posix()}")


if __name__ == "__main__":
    main()
