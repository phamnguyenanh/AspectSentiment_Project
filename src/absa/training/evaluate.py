"""Evaluation entry point for ABSA model."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from absa.data.dataset import ABSAChunkedDataset
from absa.models.multitask import PhoBERTMultiTask
from absa.training.engine import evaluate
from absa.utils.config import load_config
from absa.utils.io import read_jsonl


def run_evaluation(config_path: str, model_path: str) -> None:
    cfg = load_config(config_path)
    records = read_jsonl(cfg["dataset"]["annotated_data_path"])
    train_records, test_records = train_test_split(
        records, train_size=cfg["dataset"]["train_test_split_ratio"], random_state=cfg["project"]["random_seed"]
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["backbone_model"])
    test_dataset = ABSAChunkedDataset(
        records=test_records,
        tokenizer=tokenizer,
        max_length=int(cfg["model"]["max_length"]),
        chunk_size=int(cfg["annotation"]["chunk_size"]),
        overlap=int(cfg["annotation"]["chunk_overlap"]),
        aspects=cfg["absa"]["aspects"],
        sentiment_classes=cfg["absa"]["sentiment_classes"],
    )
    test_loader = DataLoader(test_dataset, batch_size=int(cfg["training"]["batch_size"]), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PhoBERTMultiTask(
        backbone_model=cfg["model"]["backbone_model"],
        num_aspects=len(cfg["absa"]["aspects"]),
        num_sentiments=len(cfg["absa"]["sentiment_classes"]),
        aspect_loss_weight=float(cfg["training"]["aspect_loss_weight"]),
        sentiment_loss_weight=float(cfg["training"]["sentiment_loss_weight"]),
    ).to(device)
    state = torch.load(Path(model_path), map_location=device)
    model.load_state_dict(state)

    metrics = evaluate(model, test_loader, device)
    print(f"Aspect F1: {metrics['aspect_f1']:.4f}")
    print(f"Sentiment macro F1: {metrics['sentiment_macro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PhoBERT ABSA model.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config file")
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    args = parser.parse_args()
    run_evaluation(args.config, args.model)
