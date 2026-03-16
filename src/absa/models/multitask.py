"""PhoBERT multi-task model for ABSA."""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn
from transformers import AutoModel


class PhoBERTMultiTask(nn.Module):
    """Multi-task architecture with aspect detection and sentiment heads."""

    def __init__(
        self,
        backbone_model: str,
        num_aspects: int,
        num_sentiments: int,
        aspect_loss_weight: float = 0.5,
        sentiment_loss_weight: float = 1.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_model)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.aspect_head = nn.Linear(hidden_size, num_aspects)
        self.sentiment_head = nn.Linear(hidden_size, num_aspects * num_sentiments)
        self.num_aspects = num_aspects
        self.num_sentiments = num_sentiments
        self.aspect_loss_weight = aspect_loss_weight
        self.sentiment_loss_weight = sentiment_loss_weight
        self.aspect_loss_fn = nn.BCEWithLogitsLoss()
        self.sentiment_loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        aspect_labels: Optional[torch.Tensor] = None,
        sentiment_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with optional loss computation."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)
        aspect_logits = self.aspect_head(pooled)
        sentiment_logits = self.sentiment_head(pooled).view(-1, self.num_aspects, self.num_sentiments)

        loss = None
        aspect_loss = None
        sentiment_loss = None

        if aspect_labels is not None:
            aspect_loss = self.aspect_loss_fn(aspect_logits, aspect_labels)

        if sentiment_labels is not None:
            if aspect_labels is not None:
                mask = aspect_labels > 0.5
            else:
                mask = sentiment_labels != -100
            flat_logits = sentiment_logits.reshape(-1, self.num_sentiments)
            flat_labels = sentiment_labels.reshape(-1)
            flat_mask = mask.reshape(-1)
            if flat_mask.any():
                sentiment_loss = self.sentiment_loss_fn(flat_logits[flat_mask], flat_labels[flat_mask])
            else:
                sentiment_loss = torch.tensor(0.0, device=sentiment_logits.device)

        if aspect_loss is not None or sentiment_loss is not None:
            loss = 0.0
            if aspect_loss is not None:
                loss = loss + self.aspect_loss_weight * aspect_loss
            if sentiment_loss is not None:
                loss = loss + self.sentiment_loss_weight * sentiment_loss

        return {
            "loss": loss,
            "aspect_logits": aspect_logits,
            "sentiment_logits": sentiment_logits,
        }
