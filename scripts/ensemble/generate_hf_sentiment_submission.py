#!/usr/bin/env python3
"""Generate binary submission from a HuggingFace sentiment model.

This script runs a pretrained HF classifier on both train and test text:
- train output includes probabilities plus true labels for quick sanity check
- test output includes probability file + Kaggle submission file

Binary conversion rule:
- positive class probability = sum of logits/probabilities whose label contains "pos"
- LABEL = 1 if p_pos >= threshold else 0
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from sklearn.metrics import accuracy_score, f1_score, log_loss
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HF sentiment model and generate binary submission.")
    parser.add_argument("--model-name", required=True, help="HF model id, e.g. cardiffnlp/twitter-roberta-base-sentiment-latest")
    parser.add_argument("--train-path", default="dataset/train_2022.csv")
    parser.add_argument("--test-path", default="dataset/test_no_answer_2022.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--train-prob-output", required=True, help="Output CSV path for train probabilities.")
    parser.add_argument("--test-prob-output", required=True, help="Output CSV path for test probabilities.")
    parser.add_argument("--submission-output", required=True, help="Output submission CSV path.")
    parser.add_argument("--report-output", required=True, help="Output markdown report path.")
    return parser.parse_args()


def normalize_for_twitter_models(text: str) -> str:
    parts = []
    for token in str(text).split():
        if token.startswith("@") and len(token) > 1:
            parts.append("@user")
        elif token.startswith("http"):
            parts.append("http")
        else:
            parts.append(token)
    return " ".join(parts)


def _repair_config_dict_if_needed(raw: dict) -> dict:
    """Some checkpoints ship invalid id2label (e.g. {\"0\": 0, \"1\": 1}) which breaks strict config parsing."""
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
    raw = dict(raw)
    raw["id2label"] = {str(i): names[i] for i in range(min(n, len(names)))}
    raw["label2id"] = {names[i]: i for i in range(min(n, len(names)))}
    return raw


def _config_needs_id2label_repair(model_name: str) -> bool:
    cfg_path = hf_hub_download(repo_id=model_name, filename="config.json")
    raw = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    id2 = raw.get("id2label")
    if not isinstance(id2, dict) or not id2:
        return False
    return all(isinstance(v, int) for v in id2.values())


def resolve_model_load_path(model_name: str) -> tuple[str, bool]:
    """Return (load_path, repaired_config). If config id2label is invalid, snapshot to a temp dir and fix config.json."""
    if not _config_needs_id2label_repair(model_name):
        return model_name, False
    local_dir = Path(tempfile.mkdtemp(prefix="hf_cfgfix_"))
    snapshot_download(repo_id=model_name, local_dir=str(local_dir), local_dir_use_symlinks=False)
    cfg_path = local_dir / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    fixed = _repair_config_dict_if_needed(raw)
    cfg_path.write_text(json.dumps(fixed, indent=2), encoding="utf-8")
    return str(local_dir), True


def build_positive_mask(id2label: dict[int, str]) -> np.ndarray:
    labels = [id2label[i].lower() for i in range(len(id2label))]
    mask = np.array([("pos" in name) for name in labels], dtype=bool)
    if not mask.any():
        raise ValueError(f"Cannot locate positive class from id2label={id2label}")
    return mask


@torch.inference_mode()
def predict_positive_prob(
    texts: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
    positive_mask: np.ndarray,
    batch_size: int,
    max_len: int,
    device: torch.device,
) -> np.ndarray:
    all_probs: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        p_pos = probs[:, positive_mask].sum(axis=1)
        all_probs.append(p_pos.astype(np.float64))
    return np.concatenate(all_probs, axis=0)


def main() -> None:
    args = parse_args()

    train_df = pd.read_csv(args.train_path, encoding="utf-8-sig")
    test_df = pd.read_csv(args.test_path, encoding="utf-8-sig")
    if "TEXT" not in train_df.columns or "LABEL" not in train_df.columns:
        raise ValueError("train CSV must contain TEXT and LABEL columns")
    if "TEXT" not in test_df.columns:
        raise ValueError("test CSV must contain TEXT column")

    load_path, config_repaired = resolve_model_load_path(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(load_path)
    model = AutoModelForSequenceClassification.from_pretrained(load_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    positive_mask = build_positive_mask(id2label)

    train_texts = [normalize_for_twitter_models(t) for t in train_df["TEXT"].astype(str).tolist()]
    test_texts = [normalize_for_twitter_models(t) for t in test_df["TEXT"].astype(str).tolist()]

    train_p1 = predict_positive_prob(
        texts=train_texts,
        tokenizer=tokenizer,
        model=model,
        positive_mask=positive_mask,
        batch_size=args.batch_size,
        max_len=args.max_len,
        device=device,
    )
    test_p1 = predict_positive_prob(
        texts=test_texts,
        tokenizer=tokenizer,
        model=model,
        positive_mask=positive_mask,
        batch_size=args.batch_size,
        max_len=args.max_len,
        device=device,
    )

    train_p1 = np.clip(train_p1, 1e-7, 1.0 - 1e-7)
    test_p1 = np.clip(test_p1, 1e-7, 1.0 - 1e-7)
    train_pred = (train_p1 >= args.threshold).astype(int)
    test_pred = (test_p1 >= args.threshold).astype(int)

    train_y = train_df["LABEL"].astype(int).to_numpy()
    acc = float(accuracy_score(train_y, train_pred))
    f1 = float(f1_score(train_y, train_pred))
    ll = float(log_loss(train_y, train_p1))

    train_prob_df = pd.DataFrame(
        {
            "row_id": train_df["row_id"].astype(int).to_numpy(),
            "LABEL": train_y,
            "oof_prob_0": 1.0 - train_p1,
            "oof_prob_1": train_p1,
            "oof_pred": train_pred,
        }
    )
    test_prob_df = pd.DataFrame(
        {
            "row_id": test_df["row_id"].astype(int).to_numpy(),
            "prob_0": 1.0 - test_p1,
            "prob_1": test_p1,
            "LABEL": test_pred,
        }
    )
    sub_df = pd.DataFrame({"row_id": test_df["row_id"].astype(int).to_numpy(), "LABEL": test_pred})

    for out_path in [args.train_prob_output, args.test_prob_output, args.submission_output, args.report_output]:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    train_prob_df.to_csv(args.train_prob_output, index=False)
    test_prob_df.to_csv(args.test_prob_output, index=False)
    sub_df.to_csv(args.submission_output, index=False)

    report_lines = [
        "# HF Sentiment Inference Report",
        "",
        "## Model",
        f"- model: `{args.model_name}`",
        f"- load_path: `{load_path}`",
        f"- config_repaired: `{config_repaired}`",
        f"- device: `{device}`",
        f"- labels: `{id2label}`",
        f"- positive mask: `{positive_mask.tolist()}`",
        "",
        "## Train Metrics (proxy)",
        f"- accuracy: {acc:.6f}",
        f"- f1: {f1:.6f}",
        f"- logloss: {ll:.6f}",
        "",
        "## Outputs",
        f"- train prob: `{args.train_prob_output}`",
        f"- test prob: `{args.test_prob_output}`",
        f"- submission: `{args.submission_output}`",
        f"- submission label counts: {sub_df['LABEL'].value_counts().sort_index().to_dict()}",
    ]
    Path(args.report_output).write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"Model: {args.model_name}")
    print(f"Train accuracy: {acc:.6f}")
    print(f"Train f1: {f1:.6f}")
    print(f"Train logloss: {ll:.6f}")
    print(f"Submission: {args.submission_output}")


if __name__ == "__main__":
    main()
