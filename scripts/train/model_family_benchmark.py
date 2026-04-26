#!/usr/bin/env python3
"""Benchmark model families (sparse, embedding, transformer) on a shared split."""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_text(text: str) -> str:
    t = str(text).lower().strip()
    t = " ".join(t.split())
    return t


@dataclass
class FamilyResult:
    family: str
    accuracy: float
    f1: float
    train_seconds: float
    infer_seconds: float
    notes: str


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, encodings: Dict[str, torch.Tensor], labels: Sequence[int] | None = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def run_sparse_logreg(
    x_train: List[str], y_train: np.ndarray, x_valid: List[str], y_valid: np.ndarray
) -> Tuple[FamilyResult, Dict[str, object]]:
    start = time.time()
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.98, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)),
        ]
    )
    xtr = features.fit_transform(x_train)
    clf = LogisticRegression(C=3.0, solver="liblinear", max_iter=4000, random_state=42)
    clf.fit(xtr, y_train)
    train_seconds = time.time() - start

    infer_start = time.time()
    xva = features.transform(x_valid)
    pred = clf.predict(xva)
    infer_seconds = time.time() - infer_start

    res = FamilyResult(
        family="tfidf_logreg",
        accuracy=float(accuracy_score(y_valid, pred)),
        f1=float(f1_score(y_valid, pred)),
        train_seconds=train_seconds,
        infer_seconds=infer_seconds,
        notes="word(1,2)+char(3,5) TF-IDF with LogisticRegression",
    )
    artifacts = {"features": features, "model": clf}
    return res, artifacts


def run_sparse_linearsvc(
    x_train: List[str], y_train: np.ndarray, x_valid: List[str], y_valid: np.ndarray
) -> Tuple[FamilyResult, Dict[str, object]]:
    start = time.time()
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.98, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)),
        ]
    )
    xtr = features.fit_transform(x_train)
    clf = LinearSVC(C=1.0, random_state=42)
    clf.fit(xtr, y_train)
    train_seconds = time.time() - start

    infer_start = time.time()
    xva = features.transform(x_valid)
    pred = clf.predict(xva)
    infer_seconds = time.time() - infer_start

    res = FamilyResult(
        family="tfidf_linearsvc",
        accuracy=float(accuracy_score(y_valid, pred)),
        f1=float(f1_score(y_valid, pred)),
        train_seconds=train_seconds,
        infer_seconds=infer_seconds,
        notes="word(1,2)+char(3,5) TF-IDF with LinearSVC",
    )
    artifacts = {"features": features, "model": clf}
    return res, artifacts


def run_embedding_logreg(
    x_train: List[str], y_train: np.ndarray, x_valid: List[str], y_valid: np.ndarray
) -> Tuple[FamilyResult, Dict[str, object]]:
    start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    tr_emb = embedder.encode(x_train, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    clf = LogisticRegression(C=3.0, solver="liblinear", max_iter=4000, random_state=42)
    clf.fit(tr_emb, y_train)
    train_seconds = time.time() - start

    infer_start = time.time()
    va_emb = embedder.encode(x_valid, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    pred = clf.predict(va_emb)
    infer_seconds = time.time() - infer_start

    res = FamilyResult(
        family="embedding_logreg",
        accuracy=float(accuracy_score(y_valid, pred)),
        f1=float(f1_score(y_valid, pred)),
        train_seconds=train_seconds,
        infer_seconds=infer_seconds,
        notes="MiniLM sentence embedding + LogisticRegression",
    )
    artifacts = {"embedder": embedder, "model": clf}
    return res, artifacts


def _compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "f1": float(f1_score(labels, pred)),
    }


def run_transformer_family(
    family_name: str,
    model_name: str,
    x_train: List[str],
    y_train: np.ndarray,
    x_valid: List[str],
    y_valid: np.ndarray,
    seed: int,
) -> Tuple[FamilyResult, Dict[str, object]]:
    output_dir = Path("reports/.tmp") / family_name
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    tr_enc = tokenizer(x_train, truncation=True, padding=True, max_length=128, return_tensors="pt")
    va_enc = tokenizer(x_valid, truncation=True, padding=True, max_length=128, return_tensors="pt")
    train_ds = TextDataset(tr_enc, y_train.tolist())
    valid_ds = TextDataset(va_enc, y_valid.tolist())

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        do_train=True,
        do_eval=True,
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=2,
        weight_decay=0.01,
        warmup_ratio=0.1,
        seed=seed,
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        compute_metrics=_compute_metrics,
    )

    train_start = time.time()
    trainer.train()
    train_seconds = time.time() - train_start

    infer_start = time.time()
    pred_obj = trainer.predict(valid_ds)
    infer_seconds = time.time() - infer_start
    pred = np.argmax(pred_obj.predictions, axis=1)

    result = FamilyResult(
        family=family_name,
        accuracy=float(accuracy_score(y_valid, pred)),
        f1=float(f1_score(y_valid, pred)),
        train_seconds=train_seconds,
        infer_seconds=infer_seconds,
        notes=f"{model_name} fine-tuning (2 epochs, max_len=128)",
    )
    artifacts = {"tokenizer": tokenizer, "model": trainer.model, "model_name": model_name}
    return result, artifacts


def train_full_and_predict(
    family: str,
    artifacts: Dict[str, object],
    x_full: List[str],
    y_full: np.ndarray,
    x_test: List[str],
    seed: int,
) -> np.ndarray:
    if family in {"tfidf_logreg", "tfidf_linearsvc"}:
        features = artifacts["features"]
        model = artifacts["model"]
        xtr = features.fit_transform(x_full)
        model.fit(xtr, y_full)
        xte = features.transform(x_test)
        return model.predict(xte).astype(int)

    if family == "embedding_logreg":
        embedder = artifacts["embedder"]
        model = artifacts["model"]
        tr_emb = embedder.encode(x_full, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
        model.fit(tr_emb, y_full)
        te_emb = embedder.encode(x_test, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
        return model.predict(te_emb).astype(int)

    if family in {"bert_base_uncased", "roberta_base"}:
        model_name = artifacts["model_name"]
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

        tr_enc = tokenizer(x_full, truncation=True, padding=True, max_length=128, return_tensors="pt")
        train_ds = TextDataset(tr_enc, y_full.tolist())
        output_dir = Path("reports/.tmp") / f"{family}_full"
        output_dir.mkdir(parents=True, exist_ok=True)

        args = TrainingArguments(
            output_dir=str(output_dir),
            do_train=True,
            do_eval=False,
            save_strategy="no",
            logging_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            num_train_epochs=2,
            weight_decay=0.01,
            warmup_ratio=0.1,
            seed=seed,
            report_to="none",
            disable_tqdm=True,
            fp16=torch.cuda.is_available(),
        )
        trainer = Trainer(model=model, args=args, train_dataset=train_ds)
        trainer.train()

        te_enc = tokenizer(x_test, truncation=True, padding=True, max_length=128, return_tensors="pt")
        test_ds = TextDataset(te_enc, None)
        pred_obj = trainer.predict(test_ds)
        return np.argmax(pred_obj.predictions, axis=1).astype(int)

    raise ValueError(f"Unsupported family: {family}")


def format_report(
    results: List[FamilyResult],
    best: FamilyResult,
    best_submission_path: Path,
    y_valid: np.ndarray,
    best_valid_pred: np.ndarray,
) -> str:
    cm = confusion_matrix(y_valid, best_valid_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    lines: List[str] = []
    lines.append("# Model Family Benchmark Report")
    lines.append("")
    lines.append("## 1) Purpose")
    lines.append("")
    lines.append("- Compare major model families first, then tune inside the winning family.")
    lines.append("- Shared split for all families: stratified 80/20 with seed 42.")
    lines.append("")
    lines.append("## 2) Ranked Results")
    lines.append("")
    lines.append("| Rank | Family | Accuracy | F1 | Train Sec | Infer Sec | Notes |")
    lines.append("|---:|---|---:|---:|---:|---:|---|")
    ranked = sorted(results, key=lambda r: (r.accuracy, r.f1), reverse=True)
    for idx, r in enumerate(ranked, start=1):
        lines.append(
            f"| {idx} | `{r.family}` | {r.accuracy:.4f} | {r.f1:.4f} | "
            f"{r.train_seconds:.1f} | {r.infer_seconds:.1f} | {r.notes} |"
        )
    lines.append("")
    lines.append("## 3) Best Family")
    lines.append("")
    lines.append(f"- Selected family: `{best.family}`")
    lines.append(f"- Validation accuracy: `{best.accuracy:.4f}`")
    lines.append(f"- Validation F1: `{best.f1:.4f}`")
    lines.append("- Confusion matrix on validation set:")
    lines.append(f"  - TN: `{tn}`")
    lines.append(f"  - FP: `{fp}`")
    lines.append(f"  - FN: `{fn}`")
    lines.append(f"  - TP: `{tp}`")
    lines.append("")
    lines.append("## 4) Output")
    lines.append("")
    lines.append(f"- Submission generated from best family retrained on full train: `{best_submission_path.as_posix()}`")
    lines.append("")
    lines.append("## 5) Next Step")
    lines.append("")
    lines.append("1. Run focused 10-experiment ablation only inside the winning family.")
    lines.append("2. Build a targeted hard-case set (negation/contrast/ambiguous phrases) for side evaluation.")
    lines.append("3. Consider sparse+transformer soft voting if top-2 models are close.")
    lines.append("")
    lines.append("---")
    lines.append("Generated by `python scripts/train/model_family_benchmark.py`.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark model families and generate best submission.")
    parser.add_argument("--train-path", default="dataset/train_2022.csv")
    parser.add_argument("--test-path", default="dataset/test_no_answer_2022.csv")
    parser.add_argument("--report-output", default="reports/experiments/model_family_benchmark_report.md")
    parser.add_argument("--results-output", default="reports/artifacts/model_family_benchmark_results.csv")
    parser.add_argument("--submission-output", default="submissions/model_family_best_submission.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    train_df = pd.read_csv(args.train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(args.test_path, encoding="utf-8-sig")

    texts = train_df["TEXT"].astype(str).map(normalize_text).tolist()
    labels = train_df["LABEL"].astype(int).to_numpy()
    test_texts = test_df["TEXT"].astype(str).map(normalize_text).tolist()

    x_train, x_valid, y_train, y_valid = train_test_split(
        texts, labels, test_size=0.2, random_state=args.seed, stratify=labels
    )

    families = [
        ("tfidf_logreg", run_sparse_logreg),
        ("tfidf_linearsvc", run_sparse_linearsvc),
        ("embedding_logreg", run_embedding_logreg),
    ]
    results: List[FamilyResult] = []
    family_artifacts: Dict[str, Dict[str, object]] = {}
    valid_preds: Dict[str, np.ndarray] = {}

    for name, runner in families:
        res, artifacts = runner(x_train, y_train, x_valid, y_valid)
        results.append(res)
        family_artifacts[name] = artifacts
        if name in {"tfidf_logreg", "tfidf_linearsvc"}:
            xva = artifacts["features"].transform(x_valid)
            valid_preds[name] = artifacts["model"].predict(xva).astype(int)
        elif name == "embedding_logreg":
            va_emb = artifacts["embedder"].encode(
                x_valid, batch_size=64, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True
            )
            valid_preds[name] = artifacts["model"].predict(va_emb).astype(int)
        print(f"{name}: acc={res.accuracy:.4f}, f1={res.f1:.4f}")

    transformer_specs = [
        ("bert_base_uncased", "bert-base-uncased"),
        ("roberta_base", "roberta-base"),
    ]
    for family_name, model_name in transformer_specs:
        res, artifacts = run_transformer_family(
            family_name=family_name,
            model_name=model_name,
            x_train=x_train,
            y_train=y_train,
            x_valid=x_valid,
            y_valid=y_valid,
            seed=args.seed,
        )
        results.append(res)
        family_artifacts[family_name] = artifacts

        tokenizer = artifacts["tokenizer"]
        model = artifacts["model"]
        va_enc = tokenizer(x_valid, truncation=True, padding=True, max_length=128, return_tensors="pt")
        ds = TextDataset(va_enc, None)
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir="reports/.tmp/predict",
                report_to="none",
                disable_tqdm=True,
                do_predict=True,
            ),
        )
        pred_obj = trainer.predict(ds)
        valid_preds[family_name] = np.argmax(pred_obj.predictions, axis=1).astype(int)
        print(f"{family_name}: acc={res.accuracy:.4f}, f1={res.f1:.4f}")

    ranked = sorted(results, key=lambda r: (r.accuracy, r.f1), reverse=True)
    best = ranked[0]

    best_pred_test = train_full_and_predict(
        family=best.family,
        artifacts=family_artifacts[best.family],
        x_full=texts,
        y_full=labels,
        x_test=test_texts,
        seed=args.seed,
    )

    report_output = Path(args.report_output)
    results_output = Path(args.results_output)
    submission_output = Path(args.submission_output)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    results_output.parent.mkdir(parents=True, exist_ok=True)
    submission_output.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "family": r.family,
                "accuracy": r.accuracy,
                "f1": r.f1,
                "train_seconds": r.train_seconds,
                "infer_seconds": r.infer_seconds,
                "notes": r.notes,
            }
            for r in sorted(results, key=lambda x: (x.accuracy, x.f1), reverse=True)
        ]
    ).to_csv(results_output, index=False)

    pd.DataFrame({"row_id": test_df["row_id"].astype(int), "LABEL": best_pred_test.astype(int)}).to_csv(
        submission_output, index=False
    )

    report_text = format_report(
        results=results,
        best=best,
        best_submission_path=submission_output,
        y_valid=y_valid,
        best_valid_pred=valid_preds[best.family],
    )
    report_output.write_text(report_text + "\n", encoding="utf-8")

    print(f"Best family: {best.family}")
    print(f"Best accuracy: {best.accuracy:.4f}")
    print(f"Report: {report_output.as_posix()}")
    print(f"Results CSV: {results_output.as_posix()}")
    print(f"Submission: {submission_output.as_posix()}")


if __name__ == "__main__":
    main()
