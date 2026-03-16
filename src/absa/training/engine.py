"""Training and evaluation loops."""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from absa.utils.metrics import build_sentiment_mask, compute_aspect_metrics, compute_sentiment_metrics


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    device: torch.device,
    show_progress: bool = True,
) -> float:
    """Train model for one epoch."""
    model.train()
    total_loss = 0.0
    iterator = dataloader
    if show_progress:
        iterator = tqdm(dataloader, desc="Training", leave=False)
    for batch in iterator:
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        aspect_labels = batch["aspect_labels"].to(device)
        sentiment_labels = batch["sentiment_labels"].to(device)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            aspect_labels=aspect_labels,
            sentiment_labels=sentiment_labels,
        )
        loss = outputs["loss"]
        if loss is None:
            continue
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        if show_progress:
            iterator.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / max(len(dataloader), 1)


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model and compute metrics."""
    model.eval()
    all_aspect_logits = []
    all_aspect_labels = []
    all_sentiment_logits = []
    all_sentiment_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            aspect_labels = batch["aspect_labels"].to(device)
            sentiment_labels = batch["sentiment_labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            all_aspect_logits.append(outputs["aspect_logits"].cpu().numpy())
            all_sentiment_logits.append(outputs["sentiment_logits"].cpu().numpy())
            all_aspect_labels.append(aspect_labels.cpu().numpy())
            all_sentiment_labels.append(sentiment_labels.cpu().numpy())

    aspect_logits = np.concatenate(all_aspect_logits, axis=0)
    sentiment_logits = np.concatenate(all_sentiment_logits, axis=0)
    aspect_labels = np.concatenate(all_aspect_labels, axis=0)
    sentiment_labels = np.concatenate(all_sentiment_labels, axis=0)

    aspect_metrics = compute_aspect_metrics(aspect_logits, aspect_labels)
    mask = build_sentiment_mask(aspect_labels)
    sentiment_metrics = compute_sentiment_metrics(sentiment_logits, sentiment_labels, mask)

    metrics = {**aspect_metrics, **sentiment_metrics}
    return metrics

