"""Dataset utilities for ABSA."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from absa.utils.chunking import chunk_sequence
from absa.utils.io import read_jsonl


class ABSAChunkedDataset(Dataset):
    """Chunked dataset for ABSA multi-task learning."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_length: int,
        chunk_size: int,
        overlap: int,
        aspects: List[str],
        sentiment_classes: List[str],
        records: Optional[List[Dict[str, Any]]] = None,
        jsonl_path: Optional[str] = None,
    ) -> None:
        if records is None and jsonl_path is None:
            raise ValueError("Either records or jsonl_path must be provided.")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chunk_size = min(chunk_size, max_length - 2)
        self.overlap = overlap
        self.aspects = aspects
        self.sentiment_classes = sentiment_classes
        self.sentiment_map = {label: idx for idx, label in enumerate(sentiment_classes)}

        if records is None:
            records = read_jsonl(jsonl_path)
        self.records = records
        self.features = self._build_features()

    def _build_features(self) -> List[Dict[str, torch.Tensor]]:
        features: List[Dict[str, torch.Tensor]] = []
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 1
        for record in self.records:
            text = record.get("comment", "")
            if not text:
                continue
            aspect_labels = [1.0 if record.get(a) != "none" else 0.0 for a in self.aspects]
            sentiment_labels = [
                self.sentiment_map.get(record.get(a), -100) if record.get(a) != "none" else -100
                for a in self.aspects
            ]
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
            chunks = chunk_sequence(token_ids, self.chunk_size, self.overlap)
            if not chunks:
                continue
            for chunk in chunks:
                input_ids = self.tokenizer.build_inputs_with_special_tokens(chunk)
                attention_mask = [1] * len(input_ids)
                if len(input_ids) < self.max_length:
                    padding = [pad_id] * (self.max_length - len(input_ids))
                    input_ids = input_ids + padding
                    attention_mask = attention_mask + [0] * len(padding)
                else:
                    input_ids = input_ids[: self.max_length]
                    attention_mask = attention_mask[: self.max_length]
                features.append(
                    {
                        "input_ids": torch.tensor(input_ids, dtype=torch.long),
                        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                        "aspect_labels": torch.tensor(aspect_labels, dtype=torch.float),
                        "sentiment_labels": torch.tensor(sentiment_labels, dtype=torch.long),
                    }
                )
        return features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return self.features[index]
