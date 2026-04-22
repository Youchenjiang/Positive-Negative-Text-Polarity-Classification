import argparse
import csv
import re
from pathlib import Path
from typing import Iterable, List, Optional


NOISE_TOKENS = {"num_extend"}
DEFAULT_THRESHOLD_STEPS = 81


def clean_text(text: str) -> str:
    """Clean semi-processed text and repair common broken contractions."""
    if text is None:
        text = ""

    text = str(text)

    for token in NOISE_TOKENS:
        text = re.sub(rf"\b{re.escape(token)}\b", " ", text, flags=re.IGNORECASE)

    # Repair common split contractions like "can t" -> "can't".
    text = re.sub(r"\b[Cc]an\s+t\b", lambda m: "Can't" if m.group(0)[0].isupper() else "can't", text)
    text = re.sub(r"\b[Ww]on\s+t\b", lambda m: "Won't" if m.group(0)[0].isupper() else "won't", text)

    # Repair "do n t" -> "don't" style splits.
    text = re.sub(r"\b([A-Za-z]+)\s+n\s+t\b", r"\1n't", text)

    # Repair pronoun contractions: "i m" -> "i'm", "they re" -> "they're".
    text = re.sub(r"\b(I|i)\s+m\b", lambda m: "I'm" if m.group(1) == "I" else "i'm", text)
    text = re.sub(
        r"\b(you|You|we|We|they|They|he|He|she|She|it|It)\s+(re|ve|ll|d|s)\b",
        lambda m: f"{m.group(1)}'{m.group(2)}",
        text,
    )

    text = re.sub(r"\s+", " ", text).strip()
    return text


def write_submission(output_path: str, predictions: Iterable[int]) -> None:
    """Write Kaggle-formatted submission with zero-indexed row_id."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "LABEL"])
        for idx, pred in enumerate(predictions):
            label = 1 if int(pred) > 0 else 0
            writer.writerow([idx, label])


def _detect_label_column(columns: List[str]) -> str:
    for candidate in ("LABEL", "label"):
        if candidate in columns:
            return candidate
    raise ValueError("Training CSV must contain a LABEL or label column.")


def run_pipeline(
    train_csv: str,
    test_csv: str,
    output_csv: str,
    model_name: str = "roberta-base",
    text_column: str = "text",
    max_length: int = 256,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    epochs: int = 3,
    eval_ratio: float = 0.15,
    threshold_steps: int = DEFAULT_THRESHOLD_STEPS,
    seed: int = 42,
) -> float:
    """Train a transformer classifier, optimize threshold, and generate submission."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    if text_column not in train_df.columns or text_column not in test_df.columns:
        raise ValueError(f"Both train/test must include '{text_column}' column.")

    label_column = _detect_label_column(list(train_df.columns))

    train_df[text_column] = train_df[text_column].fillna("").map(clean_text)
    test_df[text_column] = test_df[text_column].fillna("").map(clean_text)

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_df[text_column].tolist(),
        train_df[label_column].astype(int).tolist(),
        test_size=eval_ratio,
        random_state=seed,
        stratify=train_df[label_column].astype(int),
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    train_encodings = tokenizer(
        train_texts,
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    val_encodings = tokenizer(
        val_texts,
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    test_encodings = tokenizer(
        test_df[text_column].tolist(),
        truncation=True,
        padding=True,
        max_length=max_length,
    )

    class EncodedDataset(Dataset):
        def __init__(self, encodings, labels: Optional[List[int]] = None):
            self.encodings = encodings
            self.labels = labels

        def __getitem__(self, idx):
            item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
            if self.labels is not None:
                item["labels"] = torch.tensor(self.labels[idx])
            return item

        def __len__(self):
            return len(self.encodings["input_ids"])

    train_dataset = EncodedDataset(train_encodings, train_labels)
    val_dataset = EncodedDataset(val_encodings, val_labels)
    test_dataset = EncodedDataset(test_encodings)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir="./outputs",
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        evaluation_strategy="epoch",
        save_strategy="no",
        logging_strategy="epoch",
        seed=seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    trainer.train()

    val_logits = trainer.predict(val_dataset).predictions
    val_probs = torch.softmax(torch.tensor(val_logits), dim=1).numpy()[:, 1]

    best_threshold = 0.5
    best_acc = -1.0
    for threshold in np.linspace(0.1, 0.9, threshold_steps):
        preds = (val_probs >= threshold).astype(int)
        acc = accuracy_score(val_labels, preds)
        if acc > best_acc:
            best_acc = acc
            best_threshold = float(threshold)

    test_logits = trainer.predict(test_dataset).predictions
    test_probs = torch.softmax(torch.tensor(test_logits), dim=1).numpy()[:, 1]
    test_preds = (test_probs >= best_threshold).astype(int).tolist()

    write_submission(output_csv, test_preds)
    return best_threshold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Polarity classification training and submission pipeline")
    parser.add_argument("--train-csv", required=True, help="Path to train_2022.csv")
    parser.add_argument("--test-csv", required=True, help="Path to test_no_answer_2022.csv")
    parser.add_argument("--output-csv", required=True, help="Path to output submission CSV")
    parser.add_argument("--model-name", default="roberta-base", help="HuggingFace model name")
    parser.add_argument("--text-column", default="text", help="Text column name in CSV files")
    parser.add_argument("--max-length", type=int, default=256, help="Tokenizer max_length")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--eval-ratio", type=float, default=0.15)
    parser.add_argument("--threshold-steps", type=int, default=DEFAULT_THRESHOLD_STEPS)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    threshold = run_pipeline(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        output_csv=args.output_csv,
        model_name=args.model_name,
        text_column=args.text_column,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        eval_ratio=args.eval_ratio,
        threshold_steps=args.threshold_steps,
        seed=args.seed,
    )
    print(f"Best threshold: {threshold:.3f}")
