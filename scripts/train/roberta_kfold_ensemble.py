#!/usr/bin/env python3
"""Train RoBERTa with stratified K-fold and generate soft-vote submission."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, encodings: Dict[str, torch.Tensor], labels: Sequence[int] | None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


@dataclass
class FoldArtifacts:
    valid_prob: np.ndarray
    test_prob: np.ndarray


def run_fold(
    model_name: str,
    train_texts: List[str],
    train_labels: np.ndarray,
    valid_texts: List[str],
    max_len: int,
    learning_rate: float,
    epochs: float,
    batch_size: int,
    grad_accum: int,
    weight_decay: float,
    warmup_steps: int,
    label_smoothing: float,
    seed: int,
    output_dir: Path,
) -> FoldArtifacts:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    tr_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
    va_enc = tokenizer(valid_texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
    train_ds = TextDataset(tr_enc, train_labels.tolist())
    valid_ds = TextDataset(va_enc, None)

    args = TrainingArguments(
        output_dir=str(output_dir),
        do_train=True,
        do_eval=False,
        save_strategy="no",
        logging_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        label_smoothing_factor=label_smoothing,
        seed=seed,
        report_to="none",
        disable_tqdm=True,
        dataloader_num_workers=0,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds)
    trainer.train()

    valid_pred = trainer.predict(valid_ds)
    valid_prob = torch.softmax(torch.tensor(valid_pred.predictions), dim=1).numpy()

    return FoldArtifacts(valid_prob=valid_prob, test_prob=np.empty((0, 2), dtype=np.float32))


def predict_test(
    trainer: Trainer,
    tokenizer: AutoTokenizer,
    test_texts: List[str],
    max_len: int,
) -> np.ndarray:
    te_enc = tokenizer(test_texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
    test_ds = TextDataset(te_enc, None)
    pred = trainer.predict(test_ds)
    return torch.softmax(torch.tensor(pred.predictions), dim=1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="RoBERTa K-fold soft-vote submission generator")
    parser.add_argument("--train-path", default="dataset/train_2022.csv")
    parser.add_argument("--test-path", default="dataset/test_no_answer_2022.csv")
    parser.add_argument("--model-name", default="roberta-base")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--submission-output", default="submission_candidates/candidate_roberta_kfold_softvote.csv")
    parser.add_argument("--oof-output", default="reports/artifacts/roberta_kfold_oof.csv")
    parser.add_argument("--report-output", default="reports/experiments/roberta_kfold_report.md")
    parser.add_argument("--tmp-dir", default="reports/.tmp/roberta_kfold")
    args = parser.parse_args()

    set_seed(args.seed)
    train_df = pd.read_csv(args.train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(args.test_path, encoding="utf-8-sig")

    train_texts = train_df["TEXT"].astype(str).tolist()
    labels = train_df["LABEL"].astype(int).to_numpy()
    test_texts = test_df["TEXT"].astype(str).tolist()

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    oof_prob = np.zeros((len(train_df), 2), dtype=np.float32)
    test_prob_acc = np.zeros((len(test_df), 2), dtype=np.float32)

    fold_rows: List[Dict[str, float]] = []

    for fold_id, (tr_idx, va_idx) in enumerate(skf.split(np.arange(len(train_df)), labels), start=1):
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

        tr_text = [train_texts[i] for i in tr_idx]
        tr_y = labels[tr_idx]
        va_text = [train_texts[i] for i in va_idx]
        va_y = labels[va_idx]

        tr_enc = tokenizer(tr_text, truncation=True, padding=True, max_length=args.max_len, return_tensors="pt")
        va_enc = tokenizer(va_text, truncation=True, padding=True, max_length=args.max_len, return_tensors="pt")
        te_enc = tokenizer(test_texts, truncation=True, padding=True, max_length=args.max_len, return_tensors="pt")

        train_ds = TextDataset(tr_enc, tr_y.tolist())
        valid_ds = TextDataset(va_enc, None)
        test_ds = TextDataset(te_enc, None)

        out_dir = Path(args.tmp_dir) / f"fold_{fold_id}"
        out_dir.mkdir(parents=True, exist_ok=True)

        targs = TrainingArguments(
            output_dir=str(out_dir),
            do_train=True,
            do_eval=False,
            save_strategy="no",
            logging_strategy="epoch",
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=32,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            label_smoothing_factor=args.label_smoothing,
            seed=args.seed + fold_id,
            dataloader_num_workers=0,
            report_to="none",
            disable_tqdm=True,
            fp16=torch.cuda.is_available(),
        )

        trainer = Trainer(model=model, args=targs, train_dataset=train_ds)
        trainer.train()

        va_logits = trainer.predict(valid_ds).predictions
        va_prob = torch.softmax(torch.tensor(va_logits), dim=1).numpy()
        oof_prob[va_idx] = va_prob

        te_logits = trainer.predict(test_ds).predictions
        te_prob = torch.softmax(torch.tensor(te_logits), dim=1).numpy()
        test_prob_acc += te_prob

        va_pred = np.argmax(va_prob, axis=1)
        fold_acc = float(accuracy_score(va_y, va_pred))
        fold_f1 = float(f1_score(va_y, va_pred))
        fold_rows.append({"fold": fold_id, "accuracy": fold_acc, "f1": fold_f1})
        print(f"fold={fold_id} acc={fold_acc:.4f} f1={fold_f1:.4f}")

    test_prob = test_prob_acc / float(args.n_splits)
    test_pred = np.argmax(test_prob, axis=1).astype(int)

    oof_pred = np.argmax(oof_prob, axis=1)
    oof_acc = float(accuracy_score(labels, oof_pred))
    oof_f1 = float(f1_score(labels, oof_pred))

    Path(args.submission_output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row_id": test_df["row_id"].astype(int), "LABEL": test_pred}).to_csv(args.submission_output, index=False)

    Path(args.oof_output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "row_id": train_df["row_id"].astype(int),
            "LABEL": labels,
            "oof_prob_0": oof_prob[:, 0],
            "oof_prob_1": oof_prob[:, 1],
            "oof_pred": oof_pred,
        }
    ).to_csv(args.oof_output, index=False)

    report_lines = [
        "# RoBERTa K-fold Report",
        "",
        "## Configuration",
        "",
        f"- model: {args.model_name}",
        f"- n_splits: {args.n_splits}",
        f"- seed: {args.seed}",
        f"- learning_rate: {args.learning_rate}",
        f"- epochs: {args.epochs}",
        f"- batch_size: {args.batch_size}",
        f"- grad_accum: {args.grad_accum}",
        f"- max_len: {args.max_len}",
        f"- weight_decay: {args.weight_decay}",
        f"- warmup_steps: {args.warmup_steps}",
        f"- label_smoothing: {args.label_smoothing}",
        "",
        "## Fold Metrics",
        "",
        "| Fold | Accuracy | F1 |",
        "|---:|---:|---:|",
    ]

    for row in fold_rows:
        report_lines.append(f"| {int(row['fold'])} | {row['accuracy']:.4f} | {row['f1']:.4f} |")

    report_lines.extend(
        [
            "",
            "## OOF Summary",
            "",
            f"- OOF accuracy: {oof_acc:.4f}",
            f"- OOF f1: {oof_f1:.4f}",
            "",
            "## Outputs",
            "",
            f"- submission: {args.submission_output}",
            f"- oof csv: {args.oof_output}",
        ]
    )

    report_path = Path(args.report_output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"OOF accuracy={oof_acc:.4f}, OOF f1={oof_f1:.4f}")
    print(f"submission={args.submission_output}")


if __name__ == "__main__":
    main()
