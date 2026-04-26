#!/usr/bin/env python3
"""Run error-driven baseline experiments with targeted text heuristics."""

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
TOKEN_RE = re.compile(r"\w+|[^\w\s]")
NEGATION_SET = {"not", "never", "no", "n't"}
CONTRAST_MARKERS = {"but", "however", "though", "although", "yet"}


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


def mark_negation_scope(text: str, window: int = 3) -> str:
    tokens = TOKEN_RE.findall(text)
    out: List[str] = []
    scope = 0
    for tok in tokens:
        lower = tok.lower()
        if lower in NEGATION_SET:
            out.append(lower)
            scope = window
            continue
        if re.match(r"[.!?,;:]", tok):
            out.append(tok)
            scope = 0
            continue
        if scope > 0 and re.match(r"\w+", tok):
            out.append(f"NOT_{lower}")
            scope -= 1
        else:
            out.append(lower)
    return " ".join(out)


def duplicate_tail_after_contrast(text: str, tail_tokens: int = 8) -> str:
    parts = text.split()
    if not parts:
        return text
    marker_idx = -1
    for i, tok in enumerate(parts):
        if tok.lower().strip(",.;:!?") in CONTRAST_MARKERS:
            marker_idx = i
    if marker_idx == -1 or marker_idx >= len(parts) - 1:
        return text
    tail = parts[marker_idx + 1 :]
    tail = tail[-tail_tokens:] if len(tail) > tail_tokens else tail
    return f"{text} {' '.join(tail)}"


def append_last_tokens(text: str, n: int = 6) -> str:
    parts = text.split()
    if len(parts) <= n:
        return f"{text} {text}"
    return f"{text} {' '.join(parts[-n:])}"


def append_punctuation_flags(text: str) -> str:
    flags = []
    if "!" in text:
        flags.append("FLAG_EXCLAMATION")
    if "?" in text:
        flags.append("FLAG_QUESTION")
    if any(x in text.lower() for x in (" but ", " however ", " though ")):
        flags.append("FLAG_CONTRAST")
    if any(x in text.lower() for x in (" not ", " never ", " no ")):
        flags.append("FLAG_NEGATION")
    return f"{text} {' '.join(flags)}".strip()


def apply_text_mode(texts: Sequence[str], mode: str) -> List[str]:
    out: List[str] = []
    for text in texts:
        t = str(text)
        if mode == "raw":
            pass
        elif mode == "basic":
            t = normalize_basic(t)
        elif mode == "contractions":
            t = normalize_with_contractions(t)
        elif mode == "negation":
            t = mark_negation_scope(normalize_with_contractions(t))
        elif mode == "contrast_tail":
            t = duplicate_tail_after_contrast(normalize_with_contractions(t))
        elif mode == "tail_emphasis":
            t = append_last_tokens(normalize_with_contractions(t))
        elif mode == "punct_flags":
            t = append_punctuation_flags(normalize_with_contractions(t))
        elif mode == "negation_plus_contrast":
            t = mark_negation_scope(duplicate_tail_after_contrast(normalize_with_contractions(t)))
        else:
            raise ValueError(f"Unsupported text mode: {mode}")
        out.append(t)
    return out


@dataclass
class Experiment:
    exp_id: str
    hypothesis: str
    model: str  # logreg | linearsvc | ensemble
    text_mode: str
    use_word: bool
    use_char: bool
    word_ngram: Tuple[int, int]
    char_ngram: Tuple[int, int]
    min_df: int
    c_value: float
    stop_words: str | None = None


@dataclass
class Result:
    experiment: Experiment
    fold_acc: List[float]
    fold_f1: List[float]
    mean_acc: float
    std_acc: float
    mean_f1: float


def build_features(exp: Experiment) -> FeatureUnion:
    trans = []
    if exp.use_word:
        trans.append(
            (
                "word",
                TfidfVectorizer(
                    ngram_range=exp.word_ngram,
                    min_df=exp.min_df,
                    max_df=0.98,
                    sublinear_tf=True,
                    stop_words=exp.stop_words,
                ),
            )
        )
    if exp.use_char:
        trans.append(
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
    if not trans:
        raise ValueError("At least one feature branch required.")
    return FeatureUnion(trans)


def build_single_model(exp: Experiment, seed: int) -> Pipeline:
    features = build_features(exp)
    if exp.model == "linearsvc":
        clf = LinearSVC(C=exp.c_value, random_state=seed)
    else:
        clf = LogisticRegression(
            C=exp.c_value,
            solver="liblinear",
            max_iter=4000,
            random_state=seed,
        )
    return Pipeline([("features", features), ("clf", clf)])


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def predict_ensemble(train_x: List[str], train_y: np.ndarray, valid_x: List[str], exp: Experiment, seed: int) -> np.ndarray:
    # Ensemble of LogReg + LinearSVC with same features.
    base_features = build_features(exp)
    logreg = Pipeline(
        [
            ("features", base_features),
            ("clf", LogisticRegression(C=exp.c_value, solver="liblinear", max_iter=4000, random_state=seed)),
        ]
    )
    svc = Pipeline(
        [
            ("features", build_features(exp)),
            ("clf", LinearSVC(C=exp.c_value, random_state=seed)),
        ]
    )
    logreg.fit(train_x, train_y)
    svc.fit(train_x, train_y)
    p1 = logreg.predict_proba(valid_x)[:, 1]
    p2 = sigmoid(svc.decision_function(valid_x))
    return ((p1 + p2) / 2.0 >= 0.5).astype(int)


def run_one(exp: Experiment, texts: Sequence[str], y: np.ndarray, splitter: StratifiedKFold, seed: int) -> Result:
    proc = apply_text_mode(texts, exp.text_mode)
    fold_acc: List[float] = []
    fold_f1: List[float] = []
    for tr_idx, va_idx in splitter.split(proc, y):
        x_tr = [proc[i] for i in tr_idx]
        y_tr = y[tr_idx]
        x_va = [proc[i] for i in va_idx]
        y_va = y[va_idx]

        if exp.model == "ensemble":
            pred = predict_ensemble(x_tr, y_tr, x_va, exp, seed)
        else:
            pipe = build_single_model(exp, seed)
            pipe.fit(x_tr, y_tr)
            pred = pipe.predict(x_va)

        fold_acc.append(float(accuracy_score(y_va, pred)))
        fold_f1.append(float(f1_score(y_va, pred)))

    return Result(
        experiment=exp,
        fold_acc=fold_acc,
        fold_f1=fold_f1,
        mean_acc=float(np.mean(fold_acc)),
        std_acc=float(np.std(fold_acc)),
        mean_f1=float(np.mean(fold_f1)),
    )


def get_experiments() -> List[Experiment]:
    # E11 is reference from contextual round.
    return [
        Experiment("E11", "Reference hybrid TF-IDF + LogReg.", "logreg", "raw", True, True, (1, 2), (3, 5), 1, 3.0),
        Experiment("E12", "Negation scope tagging should fix hard false negatives.", "logreg", "negation", True, True, (1, 2), (3, 5), 1, 3.0),
        Experiment("E13", "Contrast-tail duplication should capture final sentiment flips.", "logreg", "contrast_tail", True, True, (1, 2), (3, 5), 1, 3.0),
        Experiment("E14", "Negation+contrast together should outperform individual heuristics.", "logreg", "negation_plus_contrast", True, True, (1, 2), (3, 5), 1, 3.0),
        Experiment("E15", "Tail emphasis should help if labels follow sentence endings.", "logreg", "tail_emphasis", True, True, (1, 2), (3, 5), 1, 3.0),
        Experiment("E16", "Punctuation flags should add pragmatic sentiment cues.", "logreg", "punct_flags", True, True, (1, 2), (3, 5), 1, 3.0),
        Experiment("E17", "Contraction normalization may reduce token split noise.", "logreg", "contractions", True, True, (1, 2), (3, 5), 1, 3.0),
        Experiment("E18", "Word stopwords removal may discard useful polarity function words.", "logreg", "raw", True, True, (1, 2), (3, 5), 1, 3.0, "english"),
        Experiment("E19", "LinearSVC can be more stable on sparse margins.", "linearsvc", "raw", True, True, (1, 2), (3, 5), 1, 1.0),
        Experiment("E20", "Soft-voting LogReg+LinearSVC may improve robustness.", "ensemble", "raw", True, True, (1, 2), (3, 5), 1, 2.0),
    ]


def config_str(exp: Experiment) -> str:
    return (
        f"model={exp.model}, text_mode={exp.text_mode}, stop_words={exp.stop_words}, "
        f"word={exp.use_word}/{exp.word_ngram}, char={exp.use_char}/{exp.char_ngram}, "
        f"min_df={exp.min_df}, C={exp.c_value}"
    )


def train_best_and_predict(exp: Experiment, train_texts: Sequence[str], train_y: np.ndarray, test_texts: Sequence[str], seed: int) -> np.ndarray:
    x_tr = apply_text_mode(train_texts, exp.text_mode)
    x_te = apply_text_mode(test_texts, exp.text_mode)
    if exp.model == "ensemble":
        logreg = Pipeline(
            [
                ("features", build_features(exp)),
                ("clf", LogisticRegression(C=exp.c_value, solver="liblinear", max_iter=4000, random_state=seed)),
            ]
        )
        svc = Pipeline([("features", build_features(exp)), ("clf", LinearSVC(C=exp.c_value, random_state=seed))])
        logreg.fit(x_tr, train_y)
        svc.fit(x_tr, train_y)
        p1 = logreg.predict_proba(x_te)[:, 1]
        p2 = sigmoid(svc.decision_function(x_te))
        return ((p1 + p2) / 2.0 >= 0.5).astype(int)

    pipe = build_single_model(exp, seed)
    pipe.fit(x_tr, train_y)
    return pipe.predict(x_te).astype(int)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run error-driven baseline experiments.")
    parser.add_argument("--train-path", default="dataset/train_2022.csv")
    parser.add_argument("--test-path", default="dataset/test_no_answer_2022.csv")
    parser.add_argument("--report-output", default="reports/experiments/baseline_error_driven_report.md")
    parser.add_argument("--csv-output", default="reports/artifacts/baseline_error_driven_results.csv")
    parser.add_argument("--submission-output", default="submissions/baseline_error_driven_best_submission.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(args.test_path, encoding="utf-8-sig")
    texts = train_df["TEXT"].astype(str).tolist()
    y = train_df["LABEL"].astype(int).to_numpy()
    test_texts = test_df["TEXT"].astype(str).tolist()

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    experiments = get_experiments()
    results: List[Result] = []

    for exp in experiments:
        r = run_one(exp, texts, y, splitter, args.seed)
        results.append(r)
        print(f"{exp.exp_id}: acc={r.mean_acc:.4f}, f1={r.mean_f1:.4f}, std={r.std_acc:.4f} | {exp.hypothesis}")

    ranked = sorted(results, key=lambda x: (x.mean_acc, x.mean_f1), reverse=True)
    ref = next(r for r in results if r.experiment.exp_id == "E11")
    best = ranked[0]

    best_pred = train_best_and_predict(best.experiment, texts, y, test_texts, args.seed)

    report_output = Path(args.report_output)
    csv_output = Path(args.csv_output)
    submission_output = Path(args.submission_output)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    submission_output.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({"row_id": test_df["row_id"].astype(int), "LABEL": best_pred}).to_csv(submission_output, index=False)

    rows = []
    for r in ranked:
        rows.append(
            {
                "exp_id": r.experiment.exp_id,
                "hypothesis": r.experiment.hypothesis,
                "config": config_str(r.experiment),
                "mean_accuracy": r.mean_acc,
                "std_accuracy": r.std_acc,
                "mean_f1": r.mean_f1,
                "delta_vs_e11": r.mean_acc - ref.mean_acc,
                "fold_acc": ",".join(f"{x:.4f}" for x in r.fold_acc),
                "fold_f1": ",".join(f"{x:.4f}" for x in r.fold_f1),
            }
        )
    pd.DataFrame(rows).to_csv(csv_output, index=False)

    lines: List[str] = []
    lines.append("# Baseline Error-Driven Experiments Report")
    lines.append("")
    lines.append("## 1) Intent")
    lines.append("")
    lines.append("- This round targets known hard patterns from prior error analysis (negation, contrast, sentence ending, pragmatics).")
    lines.append("- We keep changes controlled: one hypothesis per experiment.")
    lines.append("- Experiment count: `10` (`E11` to `E20`).")
    lines.append("")
    lines.append("## 2) Ranked Results")
    lines.append("")
    lines.append("| ID | Mean Acc | Std | Mean F1 | Delta vs E11 | Hypothesis |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for r in ranked:
        lines.append(
            f"| `{r.experiment.exp_id}` | {r.mean_acc:.4f} | {r.std_acc:.4f} | {r.mean_f1:.4f} | "
            f"{(r.mean_acc - ref.mean_acc):+.4f} | {r.experiment.hypothesis} |"
        )
    lines.append("")
    lines.append("## 3) What This Round Proves")
    lines.append("")
    lines.append("1. Error-driven text heuristics can be tested systematically without brute-force grids.")
    lines.append("2. Hybrid sparse linear models remain a strong core; targeted heuristics should be retained only if they beat E11.")
    lines.append("3. Ensemble and structure-aware text transforms are practical next levers when raw n-gram gains plateau.")
    lines.append("")
    lines.append("## 4) Best Experiment")
    lines.append("")
    lines.append(f"- Best ID: `{best.experiment.exp_id}`")
    lines.append(f"- Hypothesis: {best.experiment.hypothesis}")
    lines.append(f"- Config: `{config_str(best.experiment)}`")
    lines.append(f"- Mean CV Accuracy: `{best.mean_acc:.4f}`")
    lines.append(f"- Mean CV F1: `{best.mean_f1:.4f}`")
    lines.append(f"- Fold Accuracy: {', '.join(f'`{x:.4f}`' for x in best.fold_acc)}")
    lines.append("")
    lines.append("## 5) Outputs")
    lines.append("")
    lines.append(f"- Report: `{report_output.as_posix()}`")
    lines.append(f"- Detailed CSV: `{csv_output.as_posix()}`")
    lines.append(f"- Submission: `{submission_output.as_posix()}`")
    lines.append("")
    lines.append("---")
    lines.append("Generated by `python scripts/train/baseline_error_driven_experiments.py`.")
    report_output.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Best experiment: {best.experiment.exp_id}")
    print(f"Best mean accuracy: {best.mean_acc:.4f}")
    print(f"Report: {report_output.as_posix()}")
    print(f"CSV: {csv_output.as_posix()}")
    print(f"Submission: {submission_output.as_posix()}")


if __name__ == "__main__":
    main()
