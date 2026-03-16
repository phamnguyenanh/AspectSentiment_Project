"""Training entry point for ABSA multi-task model."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from absa.data.dataset import ABSAChunkedDataset
from absa.models.multitask import PhoBERTMultiTask
from absa.training.engine import evaluate, train_one_epoch
from absa.utils.config import load_config
from absa.utils.io import read_jsonl
from absa.utils.seed import set_seed


def split_records(
    records: List[Dict[str, Any]], ratio: float, seed: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split records into train and test sets."""
    train, test = train_test_split(records, train_size=ratio, random_state=seed, shuffle=True)
    return train, test


def run_training(config_path: str, mode_override: str | None = None) -> None:
    """Run model training based on config."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)

    mode = mode_override or cfg["project"]["mode"]
    records = read_jsonl(cfg["dataset"]["annotated_data_path"])
    if mode == "local":
        records = records[:200]

    train_records, test_records = split_records(records, cfg["dataset"]["train_test_split_ratio"], seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["backbone_model"])
    dataset_args = {
        "tokenizer": tokenizer,
        "max_length": int(cfg["model"]["max_length"]),
        "chunk_size": int(cfg["annotation"]["chunk_size"]),
        "overlap": int(cfg["annotation"]["chunk_overlap"]),
        "aspects": cfg["absa"]["aspects"],
        "sentiment_classes": cfg["absa"]["sentiment_classes"],
    }

    train_dataset = ABSAChunkedDataset(records=train_records, **dataset_args)
    test_dataset = ABSAChunkedDataset(records=test_records, **dataset_args)

    train_loader = DataLoader(train_dataset, batch_size=int(cfg["training"]["batch_size"]), shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=int(cfg["training"]["batch_size"]), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PhoBERTMultiTask(
        backbone_model=cfg["model"]["backbone_model"],
        num_aspects=len(cfg["absa"]["aspects"]),
        num_sentiments=len(cfg["absa"]["sentiment_classes"]),
        aspect_loss_weight=float(cfg["training"]["aspect_loss_weight"]),
        sentiment_loss_weight=float(cfg["training"]["sentiment_loss_weight"]),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["learning_rate"]))
    total_steps = len(train_loader) * int(cfg["training"]["epochs"])
    warmup_steps = int(total_steps * float(cfg["training"]["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    for epoch in range(int(cfg["training"]["epochs"])):
        avg_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        metrics = evaluate(model, test_loader, device)
        print(
            f"Epoch {epoch + 1}: loss={avg_loss:.4f}, "
            f"aspect_f1={metrics['aspect_f1']:.4f}, sentiment_macro_f1={metrics['sentiment_macro_f1']:.4f}"
        )

    output_dir = Path("checkpoints")
    output_dir.mkdir(exist_ok=True)
    model_path = output_dir / "phobert_absa.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PhoBERT ABSA model.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config file")
    parser.add_argument("--mode", choices=["local", "kaggle"], help="Override mode")
    args = parser.parse_args()
    run_training(args.config, mode_override=args.mode)
