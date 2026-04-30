#!/usr/bin/env python3
"""Fine-tune the selected third sentiment backbone with stratified K-fold.

This is the formal third-model pipeline for the final sprint. It upgrades a
sentiment-specialized HF checkpoint (default: Elron/deberta-v3-large-sentiment)
from zero-shot diagnostics into the same artifact standard used by the
RoBERTa/DeBERTa branches:

- leakage-safe stratified OOF probabilities
- averaged test probabilities
- Kaggle submission
- markdown report with fold metrics and integrity details
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Formal K-fold fine-tune pipeline for the third sentiment model.")
    parser.add_argument("--train-path", default="dataset/train_2022.csv")
    parser.add_argument("--test-path", default="dataset/test_no_answer_2022.csv")
    parser.add_argument("--model-name", default="Elron/deberta-v3-large-sentiment")
    parser.add_argument(
        "--repaired-model-dir",
        default="reports/.tmp/hf_repaired/elron_deberta_v3_large_sentiment",
        help="Stable local directory for repaired HF checkpoint metadata.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--fp16", action="store_true", help="Enable fp16 mixed precision training when CUDA is available.")
    parser.add_argument("--dry-run", action="store_true", help="Validate data/model metadata and write no model outputs.")
    parser.add_argument(
        "--submission-output",
        default="submission_candidates/day5_queue/candidate_day5_formal_elron_deberta_v3_large_kfold.csv",
    )
    parser.add_argument(
        "--test-prob-output",
        default="reports/artifacts/test_prob_elron_deberta_v3_large_sent_kfold_seed42.csv",
    )
    parser.add_argument(
        "--oof-output",
        default="reports/artifacts/elron_deberta_v3_large_sent_kfold_oof_seed42.csv",
    )
    parser.add_argument(
        "--report-output",
        default="reports/experiments/day5_elron_deberta_v3_large_sent_kfold_report.md",
    )
    parser.add_argument("--tmp-dir", default="reports/.tmp/third_model_kfold")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _repair_config_dict_if_needed(raw: dict) -> dict:
    """Fix checkpoints that publish numeric id2label values rejected by newer transformers."""
    id2 = raw.get("id2label")
    if not isinstance(id2, dict):
        return raw
    vals = list(id2.values())
    if not vals or not all(isinstance(v, int) for v in vals):
        return raw
    n = int(raw.get("num_labels", len(id2)))
    if n == 3:
        names = ["negative", "neutral", "positive"]
    elif n == 2:
        names = ["negative", "positive"]
    else:
        names = [f"label_{i}" for i in range(n)]
    fixed = dict(raw)
    fixed["id2label"] = {str(i): names[i] for i in range(n)}
    fixed["label2id"] = {names[i]: i for i in range(n)}
    return fixed


def _config_needs_id2label_repair(model_name: str) -> bool:
    cfg_path = hf_hub_download(repo_id=model_name, filename="config.json")
    raw = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    id2 = raw.get("id2label")
    return isinstance(id2, dict) and bool(id2) and all(isinstance(v, int) for v in id2.values())


def resolve_model_load_path(model_name: str, repaired_model_dir: str) -> tuple[str, bool]:
    """Return a load path; snapshot and repair config when the HF metadata is incompatible."""
    if not _config_needs_id2label_repair(model_name):
        return model_name, False
    local_dir = Path(repaired_model_dir)
    snapshot_download(repo_id=model_name, local_dir=str(local_dir), local_dir_use_symlinks=False)
    cfg_path = local_dir / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_path.write_text(json.dumps(_repair_config_dict_if_needed(raw), indent=2), encoding="utf-8")
    return str(local_dir), True


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, encodings: dict[str, torch.Tensor], labels: Sequence[int] | None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def validate_input_frames(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_required = {"row_id", "TEXT", "LABEL"}
    test_required = {"row_id", "TEXT"}
    missing_train = train_required.difference(train_df.columns)
    missing_test = test_required.difference(test_df.columns)
    if missing_train:
        raise ValueError(f"train CSV missing columns: {sorted(missing_train)}")
    if missing_test:
        raise ValueError(f"test CSV missing columns: {sorted(missing_test)}")
    if train_df["row_id"].duplicated().any() or test_df["row_id"].duplicated().any():
        raise ValueError("row_id must be unique in both train and test CSVs.")
    labels = set(train_df["LABEL"].astype(int).unique().tolist())
    if labels != {0, 1}:
        raise ValueError(f"Expected binary labels {{0, 1}}, got {sorted(labels)}")


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(x)
    return exp / np.sum(exp, axis=1, keepdims=True)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_df = pd.read_csv(args.train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(args.test_path, encoding="utf-8-sig")
    validate_input_frames(train_df, test_df)

    load_path, config_repaired = resolve_model_load_path(args.model_name, args.repaired_model_dir)
    tokenizer = AutoTokenizer.from_pretrained(load_path)

    train_texts = train_df["TEXT"].astype(str).tolist()
    test_texts = test_df["TEXT"].astype(str).tolist()
    labels = train_df["LABEL"].astype(int).to_numpy()

    if args.dry_run:
        print(f"model_name={args.model_name}")
        print(f"load_path={load_path}")
        print(f"config_repaired={config_repaired}")
        print(f"repaired_model_dir={args.repaired_model_dir}")
        print(f"train_rows={len(train_df)} test_rows={len(test_df)}")
        print(f"label_counts={train_df['LABEL'].value_counts().sort_index().to_dict()}")
        print("dry_run=ok")
        return

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    oof_prob = np.zeros((len(train_df), 2), dtype=np.float32)
    test_prob_acc = np.zeros((len(test_df), 2), dtype=np.float32)
    fold_rows: list[dict[str, float]] = []

    for fold_id, (tr_idx, va_idx) in enumerate(skf.split(np.arange(len(train_df)), labels), start=1):
        fold_seed = args.seed + fold_id
        set_seed(fold_seed)

        model = AutoModelForSequenceClassification.from_pretrained(
            load_path,
            num_labels=2,
            ignore_mismatched_sizes=True,
            id2label={0: "negative", 1: "positive"},
            label2id={"negative": 0, "positive": 1},
        )

        tr_text = [train_texts[i] for i in tr_idx]
        va_text = [train_texts[i] for i in va_idx]
        tr_y = labels[tr_idx]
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
            per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            label_smoothing_factor=args.label_smoothing,
            seed=fold_seed,
            dataloader_num_workers=0,
            report_to="none",
            disable_tqdm=True,
            fp16=args.fp16 and torch.cuda.is_available(),
        )

        trainer = Trainer(model=model, args=targs, train_dataset=train_ds)
        trainer.train()

        va_logits = trainer.predict(valid_ds).predictions
        va_prob = softmax_np(np.asarray(va_logits))
        oof_prob[va_idx] = va_prob

        te_logits = trainer.predict(test_ds).predictions
        te_prob = softmax_np(np.asarray(te_logits))
        test_prob_acc += te_prob

        va_pred = np.argmax(va_prob, axis=1)
        fold_acc = float(accuracy_score(va_y, va_pred))
        fold_f1 = float(f1_score(va_y, va_pred))
        fold_ll = float(log_loss(va_y, np.clip(va_prob[:, 1], 1e-7, 1.0 - 1e-7)))
        fold_rows.append({"fold": fold_id, "accuracy": fold_acc, "f1": fold_f1, "logloss": fold_ll})
        print(f"fold={fold_id} acc={fold_acc:.4f} f1={fold_f1:.4f} logloss={fold_ll:.4f}")

    test_prob = test_prob_acc / float(args.n_splits)
    test_pred = np.argmax(test_prob, axis=1).astype(int)
    oof_pred = np.argmax(oof_prob, axis=1)

    oof_acc = float(accuracy_score(labels, oof_pred))
    oof_f1 = float(f1_score(labels, oof_pred))
    oof_ll = float(log_loss(labels, np.clip(oof_prob[:, 1], 1e-7, 1.0 - 1e-7)))

    submission = pd.DataFrame({"row_id": test_df["row_id"].astype(int).to_numpy(), "LABEL": test_pred})
    test_prob_df = pd.DataFrame(
        {
            "row_id": test_df["row_id"].astype(int).to_numpy(),
            "prob_0": test_prob[:, 0],
            "prob_1": test_prob[:, 1],
            "LABEL": test_pred,
        }
    )
    oof_df = pd.DataFrame(
        {
            "row_id": train_df["row_id"].astype(int).to_numpy(),
            "LABEL": labels,
            "oof_prob_0": oof_prob[:, 0],
            "oof_prob_1": oof_prob[:, 1],
            "oof_pred": oof_pred,
        }
    )

    for path in [args.submission_output, args.test_prob_output, args.oof_output, args.report_output]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    submission.to_csv(args.submission_output, index=False)
    test_prob_df.to_csv(args.test_prob_output, index=False)
    oof_df.to_csv(args.oof_output, index=False)

    report_lines = [
        "# Third Model K-fold Fine-tune Report",
        "",
        "## Configuration",
        f"- model: `{args.model_name}`",
        f"- load_path: `{load_path}`",
        f"- config_repaired: `{config_repaired}`",
        f"- n_splits: {args.n_splits}",
        f"- seed: {args.seed}",
        f"- learning_rate: {args.learning_rate}",
        f"- epochs: {args.epochs}",
        f"- batch_size: {args.batch_size}",
        f"- eval_batch_size: {args.eval_batch_size}",
        f"- grad_accum: {args.grad_accum}",
        f"- max_len: {args.max_len}",
        f"- weight_decay: {args.weight_decay}",
        f"- warmup_steps: {args.warmup_steps}",
        f"- label_smoothing: {args.label_smoothing}",
        f"- fp16: {args.fp16 and torch.cuda.is_available()}",
        "",
        "## Fold Metrics",
        "| Fold | Accuracy | F1 | LogLoss |",
        "|---:|---:|---:|---:|",
    ]
    for row in fold_rows:
        report_lines.append(
            f"| {int(row['fold'])} | {row['accuracy']:.4f} | {row['f1']:.4f} | {row['logloss']:.4f} |"
        )

    report_lines.extend(
        [
            "",
            "## OOF Summary",
            f"- OOF accuracy: {oof_acc:.6f}",
            f"- OOF f1: {oof_f1:.6f}",
            f"- OOF logloss: {oof_ll:.6f}",
            "",
            "## Output Integrity",
            f"- train rows: {len(oof_df)}",
            f"- test rows: {len(test_prob_df)}",
            f"- submission rows: {len(submission)}",
            f"- submission label counts: {submission['LABEL'].value_counts().sort_index().to_dict()}",
            "",
            "## Outputs",
            f"- submission: `{args.submission_output}`",
            f"- test prob csv: `{args.test_prob_output}`",
            f"- oof csv: `{args.oof_output}`",
        ]
    )
    Path(args.report_output).write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"OOF accuracy={oof_acc:.6f}, OOF f1={oof_f1:.6f}, OOF logloss={oof_ll:.6f}")
    print(f"submission={args.submission_output}")
    print(f"test_prob={args.test_prob_output}")
    print(f"oof={args.oof_output}")


if __name__ == "__main__":
    main()
