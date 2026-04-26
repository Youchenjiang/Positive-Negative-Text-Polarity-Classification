#!/usr/bin/env python3
"""Run focused RoBERTa experiments and generate submission strategy candidates."""

from __future__ import annotations

import argparse
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:])")
MULTI_SPACE_RE = re.compile(r"\s{2,}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_basic(text: str) -> str:
    lowered = str(text).lower().strip()
    no_space_before_punct = SPACE_BEFORE_PUNCT_RE.sub(r"\1", lowered)
    single_spaced = MULTI_SPACE_RE.sub(" ", no_space_before_punct)
    return single_spaced


def normalize_contractions(text: str) -> str:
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
    }
    for src, dst in replacements.items():
        t = t.replace(src, dst)
    return t


def apply_text_mode(texts: Sequence[str], mode: str) -> List[str]:
    if mode == "raw":
        return [str(x) for x in texts]
    if mode == "basic":
        return [normalize_basic(x) for x in texts]
    if mode == "contractions":
        return [normalize_contractions(x) for x in texts]
    raise ValueError(f"Unsupported text mode: {mode}")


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
class Experiment:
    exp_id: str
    hypothesis: str
    text_mode: str
    learning_rate: float
    epochs: float
    batch_size: int
    grad_accum: int
    max_len: int
    weight_decay: float
    warmup_steps: int
    label_smoothing: float
    seed: int


@dataclass
class ExperimentResult:
    experiment: Experiment
    accuracy: float
    f1: float
    train_seconds: float
    infer_seconds: float
    pred_valid: np.ndarray
    prob_valid: np.ndarray


def build_experiments() -> List[Experiment]:
    return [
        Experiment("R01", "Reference setting from family benchmark.", "raw", 2e-5, 2.0, 16, 1, 128, 0.01, 100, 0.0, 42),
        Experiment("R02", "Lower LR may stabilize updates for ambiguous samples.", "raw", 1e-5, 2.0, 16, 1, 128, 0.01, 100, 0.0, 42),
        Experiment("R03", "Higher LR may find stronger minima quickly.", "raw", 3e-5, 2.0, 16, 1, 128, 0.01, 100, 0.0, 42),
        Experiment("R04", "Longer training could improve contextual fitting.", "raw", 2e-5, 3.0, 16, 1, 128, 0.01, 150, 0.0, 42),
        Experiment("R05", "Longer max_len may capture full sentiment turns.", "raw", 2e-5, 2.0, 16, 1, 160, 0.01, 100, 0.0, 42),
        Experiment("R06", "Smaller batch with accumulation can regularize training.", "raw", 2e-5, 2.0, 8, 2, 128, 0.01, 100, 0.0, 42),
        Experiment("R07", "Higher weight decay may reduce overfitting.", "raw", 2e-5, 2.0, 16, 1, 128, 0.05, 100, 0.0, 42),
        Experiment("R08", "Basic normalization could reduce spacing noise.", "basic", 2e-5, 2.0, 16, 1, 128, 0.01, 100, 0.0, 42),
        Experiment("R09", "Contraction repair may help negation-heavy phrases.", "contractions", 2e-5, 2.0, 16, 1, 128, 0.01, 100, 0.0, 42),
        Experiment("R10", "Label smoothing may improve generalization on borderline texts.", "raw", 2e-5, 2.0, 16, 1, 128, 0.01, 100, 0.05, 42),
    ]


def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=1)
    return {"accuracy": float(accuracy_score(labels, pred)), "f1": float(f1_score(labels, pred))}


def train_and_eval(
    exp: Experiment,
    model_name: str,
    x_train: List[str],
    y_train: np.ndarray,
    x_valid: List[str],
    y_valid: np.ndarray,
    tmp_root: Path,
) -> ExperimentResult:
    set_seed(exp.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    tr_enc = tokenizer(x_train, truncation=True, padding=True, max_length=exp.max_len, return_tensors="pt")
    va_enc = tokenizer(x_valid, truncation=True, padding=True, max_length=exp.max_len, return_tensors="pt")
    train_ds = TextDataset(tr_enc, y_train.tolist())
    valid_ds = TextDataset(va_enc, y_valid.tolist())

    out_dir = tmp_root / exp.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out_dir),
        do_train=True,
        do_eval=True,
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        learning_rate=exp.learning_rate,
        per_device_train_batch_size=exp.batch_size,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=exp.grad_accum,
        num_train_epochs=exp.epochs,
        weight_decay=exp.weight_decay,
        warmup_steps=exp.warmup_steps,
        label_smoothing_factor=exp.label_smoothing,
        seed=exp.seed,
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=valid_ds, compute_metrics=compute_metrics)

    train_start = time.time()
    trainer.train()
    train_seconds = time.time() - train_start

    infer_start = time.time()
    pred_obj = trainer.predict(valid_ds)
    infer_seconds = time.time() - infer_start
    logits = pred_obj.predictions
    prob = torch.softmax(torch.tensor(logits), dim=1).numpy()
    pred = np.argmax(logits, axis=1)

    return ExperimentResult(
        experiment=exp,
        accuracy=float(accuracy_score(y_valid, pred)),
        f1=float(f1_score(y_valid, pred)),
        train_seconds=train_seconds,
        infer_seconds=infer_seconds,
        pred_valid=pred,
        prob_valid=prob,
    )


def train_full_predict(
    exp: Experiment,
    model_name: str,
    train_texts: List[str],
    train_labels: np.ndarray,
    test_texts: List[str],
    tmp_root: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    set_seed(exp.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    tr_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=exp.max_len, return_tensors="pt")
    train_ds = TextDataset(tr_enc, train_labels.tolist())
    out_dir = tmp_root / f"{exp.exp_id}_full"
    out_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out_dir),
        do_train=True,
        do_eval=False,
        save_strategy="no",
        logging_strategy="epoch",
        learning_rate=exp.learning_rate,
        per_device_train_batch_size=exp.batch_size,
        gradient_accumulation_steps=exp.grad_accum,
        num_train_epochs=exp.epochs,
        weight_decay=exp.weight_decay,
        warmup_steps=exp.warmup_steps,
        label_smoothing_factor=exp.label_smoothing,
        seed=exp.seed,
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds)
    trainer.train()

    te_enc = tokenizer(test_texts, truncation=True, padding=True, max_length=exp.max_len, return_tensors="pt")
    test_ds = TextDataset(te_enc, None)
    pred_obj = trainer.predict(test_ds)
    prob = torch.softmax(torch.tensor(pred_obj.predictions), dim=1).numpy()
    pred = np.argmax(pred_obj.predictions, axis=1).astype(int)
    return pred, prob


def disagreement(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a != b))


def main() -> None:
    parser = argparse.ArgumentParser(description="Focused RoBERTa experiments and submission strategy.")
    parser.add_argument("--train-path", default="dataset/train_2022.csv")
    parser.add_argument("--test-path", default="dataset/test_no_answer_2022.csv")
    parser.add_argument("--model-name", default="roberta-base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-csv", default="reports/artifacts/roberta_focused_results.csv")
    parser.add_argument("--report-output", default="reports/planning/submission_strategy_report.md")
    parser.add_argument("--candidate-dir", default="submission_candidates")
    parser.add_argument("--tmp-dir", default="reports/.tmp/roberta_focused")
    args = parser.parse_args()

    set_seed(args.seed)
    train_df = pd.read_csv(args.train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(args.test_path, encoding="utf-8-sig")

    full_texts_raw = train_df["TEXT"].astype(str).tolist()
    labels = train_df["LABEL"].astype(int).to_numpy()
    test_texts_raw = test_df["TEXT"].astype(str).tolist()

    idx = np.arange(len(train_df))
    train_idx, valid_idx = train_test_split(idx, test_size=0.2, random_state=args.seed, stratify=labels)
    y_train = labels[train_idx]
    y_valid = labels[valid_idx]

    experiments = build_experiments()
    tmp_root = Path(args.tmp_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)

    results: List[ExperimentResult] = []
    for exp in experiments:
        tr_texts = apply_text_mode([full_texts_raw[i] for i in train_idx], exp.text_mode)
        va_texts = apply_text_mode([full_texts_raw[i] for i in valid_idx], exp.text_mode)
        res = train_and_eval(exp, args.model_name, tr_texts, y_train, va_texts, y_valid, tmp_root)
        results.append(res)
        print(f"{exp.exp_id}: acc={res.accuracy:.4f}, f1={res.f1:.4f}, train_s={res.train_seconds:.1f}")

    ranked = sorted(results, key=lambda r: (r.accuracy, r.f1), reverse=True)
    top3 = ranked[:3]

    candidate_dir = Path(args.candidate_dir)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    candidate_rows = []
    candidate_preds: Dict[str, np.ndarray] = {}
    candidate_probs: Dict[str, np.ndarray] = {}

    for rank, r in enumerate(top3, start=1):
        mode_full_train = apply_text_mode(full_texts_raw, r.experiment.text_mode)
        mode_test = apply_text_mode(test_texts_raw, r.experiment.text_mode)
        pred_test, prob_test = train_full_predict(
            r.experiment, args.model_name, mode_full_train, labels, mode_test, tmp_root
        )
        fname = f"candidate_{rank:02d}_{r.experiment.exp_id}.csv"
        out_path = candidate_dir / fname
        pd.DataFrame({"row_id": test_df["row_id"].astype(int), "LABEL": pred_test}).to_csv(out_path, index=False)
        candidate_preds[r.experiment.exp_id] = pred_test
        candidate_probs[r.experiment.exp_id] = prob_test
        candidate_rows.append(
            {
                "candidate": r.experiment.exp_id,
                "rank_by_valid": rank,
                "valid_accuracy": r.accuracy,
                "valid_f1": r.f1,
                "text_mode": r.experiment.text_mode,
                "learning_rate": r.experiment.learning_rate,
                "epochs": r.experiment.epochs,
                "batch_size": r.experiment.batch_size,
                "grad_accum": r.experiment.grad_accum,
                "max_len": r.experiment.max_len,
                "weight_decay": r.experiment.weight_decay,
                "label_smoothing": r.experiment.label_smoothing,
                "file": out_path.as_posix(),
            }
        )

    ensemble_prob = np.mean([candidate_probs[r.experiment.exp_id] for r in top3], axis=0)
    ensemble_pred = np.argmax(ensemble_prob, axis=1).astype(int)
    ensemble_path = candidate_dir / "candidate_ensemble_top3_softvote.csv"
    pd.DataFrame({"row_id": test_df["row_id"].astype(int), "LABEL": ensemble_pred}).to_csv(ensemble_path, index=False)

    # Risk-aware recommendation:
    # - Safe: best validation score (rank 1)
    # - Upside: among other top candidates, highest disagreement vs safe with <=0.01 acc drop
    safe = top3[0]
    safe_id = safe.experiment.exp_id
    safe_pred = candidate_preds[safe_id]

    upside_pool: List[Tuple[float, float, ExperimentResult]] = []
    for r in top3[1:]:
        delta = safe.accuracy - r.accuracy
        div = disagreement(safe_pred, candidate_preds[r.experiment.exp_id])
        if delta <= 0.01:
            upside_pool.append((div, -delta, r))
    if upside_pool:
        upside = sorted(upside_pool, key=lambda x: (x[0], x[1]), reverse=True)[0][2]
    else:
        upside = top3[1]

    # Save complete results
    Path(args.results_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "exp_id": r.experiment.exp_id,
                "hypothesis": r.experiment.hypothesis,
                "accuracy": r.accuracy,
                "f1": r.f1,
                "train_seconds": r.train_seconds,
                "infer_seconds": r.infer_seconds,
                "text_mode": r.experiment.text_mode,
                "learning_rate": r.experiment.learning_rate,
                "epochs": r.experiment.epochs,
                "batch_size": r.experiment.batch_size,
                "grad_accum": r.experiment.grad_accum,
                "max_len": r.experiment.max_len,
                "weight_decay": r.experiment.weight_decay,
                "warmup_steps": r.experiment.warmup_steps,
                "label_smoothing": r.experiment.label_smoothing,
                "seed": r.experiment.seed,
            }
            for r in ranked
        ]
    ).to_csv(args.results_csv, index=False)

    # Strategy report
    report_lines: List[str] = []
    report_lines.append("# Submission Strategy Report")
    report_lines.append("")
    report_lines.append("## 1) Strategy Principle")
    report_lines.append("")
    report_lines.append("- Do not treat local score as absolute truth; use it to build a diverse candidate pool.")
    report_lines.append("- Use daily two-submission budget as: `safe first`, `upside second`.")
    report_lines.append("- Keep a stable fallback candidate across days to avoid end-stage regression.")
    report_lines.append("")
    report_lines.append("## 2) RoBERTa Focused Experiment Ranking")
    report_lines.append("")
    report_lines.append("| Rank | ID | Acc | F1 | Key Changes |")
    report_lines.append("|---:|---|---:|---:|---|")
    for i, r in enumerate(ranked, start=1):
        key_changes = (
            f"mode={r.experiment.text_mode}, lr={r.experiment.learning_rate}, ep={r.experiment.epochs}, "
            f"bs={r.experiment.batch_size}, ga={r.experiment.grad_accum}, len={r.experiment.max_len}, "
            f"wd={r.experiment.weight_decay}, ls={r.experiment.label_smoothing}"
        )
        report_lines.append(f"| {i} | `{r.experiment.exp_id}` | {r.accuracy:.4f} | {r.f1:.4f} | `{key_changes}` |")
    report_lines.append("")
    report_lines.append("## 3) Candidate Pool")
    report_lines.append("")
    report_lines.append("| Candidate | Source | Valid Acc | Valid F1 | File |")
    report_lines.append("|---|---|---:|---:|---|")
    for c in candidate_rows:
        report_lines.append(
            f"| `{c['candidate']}` | top-{c['rank_by_valid']} | {c['valid_accuracy']:.4f} | {c['valid_f1']:.4f} | `{c['file']}` |"
        )
    report_lines.append(
        f"| `ENSEMBLE_TOP3` | soft-vote of top-3 | n/a | n/a | `{ensemble_path.as_posix()}` |"
    )
    report_lines.append("")
    report_lines.append("## 4) Daily Two-Submission Plan")
    report_lines.append("")
    report_lines.append("### Today")
    report_lines.append("")
    report_lines.append(
        f"1. **Safe submission**: `{safe_id}` (best local validation, lowest immediate regret)."
    )
    report_lines.append(
        f"2. **Upside submission**: `{upside.experiment.exp_id}` (close local score with higher prediction diversity vs safe)."
    )
    report_lines.append("")
    report_lines.append("### Why this reduces risk")
    report_lines.append("")
    report_lines.append("- Safe candidate protects leaderboard floor.")
    report_lines.append("- Upside candidate explores a nearby but behaviorally different model.")
    report_lines.append("- Ensemble candidate remains as a reserve option for later days.")
    report_lines.append("")
    report_lines.append("## 5) Next Decision Rule (After Kaggle Feedback)")
    report_lines.append("")
    report_lines.append("1. If upside > safe on Kaggle, shift next day search around upside config neighborhood.")
    report_lines.append("2. If safe > upside, keep safe as anchor and test one orthogonal variant (not minor LR tweak).")
    report_lines.append("3. Never spend both daily submissions on near-identical configurations.")
    report_lines.append("")
    report_lines.append("---")
    report_lines.append("Generated by `python scripts/train/roberta_submission_strategy.py`.")

    Path(args.report_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_output).write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"Top safe candidate: {safe_id}")
    print(f"Top upside candidate: {upside.experiment.exp_id}")
    print(f"Results CSV: {args.results_csv}")
    print(f"Strategy report: {args.report_output}")
    print(f"Candidate dir: {candidate_dir.as_posix()}")


if __name__ == "__main__":
    main()
