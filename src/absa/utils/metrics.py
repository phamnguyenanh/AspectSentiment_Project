"""Evaluation metrics for ABSA."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def compute_aspect_metrics(
    aspect_logits: np.ndarray, aspect_labels: np.ndarray, threshold: float = 0.0
) -> Dict[str, float]:
    """Compute precision, recall, and F1 for aspect detection."""
    preds = (aspect_logits > threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        aspect_labels, preds, average="macro", zero_division=0
    )
    return {
        "aspect_precision": float(precision),
        "aspect_recall": float(recall),
        "aspect_f1": float(f1),
    }


def compute_sentiment_metrics(
    sentiment_logits: np.ndarray, sentiment_labels: np.ndarray, mask: np.ndarray
) -> Dict[str, float]:
    """Compute sentiment accuracy and F1 scores with masking."""
    flat_logits = sentiment_logits.reshape(-1, sentiment_logits.shape[-1])
    flat_labels = sentiment_labels.reshape(-1)
    flat_mask = mask.reshape(-1)
    if flat_mask.sum() == 0:
        return {"sentiment_accuracy": 0.0, "sentiment_macro_f1": 0.0, "sentiment_micro_f1": 0.0}
    valid_logits = flat_logits[flat_mask]
    valid_labels = flat_labels[flat_mask]
    preds = valid_logits.argmax(axis=1)
    return {
        "sentiment_accuracy": float(accuracy_score(valid_labels, preds)),
        "sentiment_macro_f1": float(f1_score(valid_labels, preds, average="macro")),
        "sentiment_micro_f1": float(f1_score(valid_labels, preds, average="micro")),
    }


def build_sentiment_mask(aspect_labels: np.ndarray) -> np.ndarray:
    """Build a mask indicating which aspect sentiments should be scored."""
    return aspect_labels > 0.5
