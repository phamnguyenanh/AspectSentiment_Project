"""Smoke tests for ABSA project."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
sys.path.append(str(SRC_PATH))

from absa.data.dataset import ABSAChunkedDataset  # noqa: E402
from absa.models.multitask import PhoBERTMultiTask  # noqa: E402
from absa.utils.text import clean_comment  # noqa: E402


def run_smoke_test() -> None:
    """Run a minimal smoke test across core modules."""
    raw_comment = "Đồ ăn ngon!!! 😍"
    cleaned = clean_comment(raw_comment)
    assert cleaned, "Preprocessing should return non-empty text"
    assert "<EMOJI_SMILE>" in cleaned, "Emoji should be preserved as a token"

    records = [
        {
            "id": 1,
            "comment": cleaned,
            "food": "pos",
            "price": "none",
            "service": "none",
            "ambience": "none",
            "overall": "pos",
        }
    ]

    tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
    dataset = ABSAChunkedDataset(
        records=records,
        tokenizer=tokenizer,
        max_length=256,
        chunk_size=256,
        overlap=30,
        aspects=["food", "price", "service", "ambience", "overall"],
        sentiment_classes=["pos", "neu", "neg"],
    )

    sample = dataset[0]
    model = PhoBERTMultiTask(
        backbone_model="vinai/phobert-base",
        num_aspects=5,
        num_sentiments=3,
    )
    model.eval()

    with torch.no_grad():
        outputs = model(
            input_ids=sample["input_ids"].unsqueeze(0),
            attention_mask=sample["attention_mask"].unsqueeze(0),
        )

    assert outputs["aspect_logits"].shape[-1] == 5
    assert outputs["sentiment_logits"].shape[-1] == 3


if __name__ == "__main__":
    run_smoke_test()
    print("Smoke test passed.")
