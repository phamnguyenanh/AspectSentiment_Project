"""Dataset preprocessing pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from absa.utils.text import clean_comment, is_valid_comment


def detect_comment_column(df: pd.DataFrame) -> str:
    """Detect the comment column in the input dataframe."""
    candidate_cols = ["comment", "review", "text", "content", "Comment"]
    for col in candidate_cols:
        if col in df.columns:
            return col
    raise ValueError(
        "No comment column found. Expected one of: comment, review, text, content, Comment."
    )


def detect_rating_column(df: pd.DataFrame) -> str:
    """Detect the rating/label column in the input dataframe."""
    candidate_cols = ["rating", "label", "sentiment", "Rating"]
    for col in candidate_cols:
        if col in df.columns:
            return col
    raise ValueError(
        "No rating column found. Expected one of: rating, label, sentiment, Rating."
    )


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalize comments in a dataframe."""
    comment_col = detect_comment_column(df)
    cleaned = []
    for text in df[comment_col].tolist():
        if not is_valid_comment(text):
            cleaned.append("")
            continue
        cleaned.append(clean_comment(text))
    df = df.copy()
    df[comment_col] = cleaned
    df = df[df[comment_col] != ""].reset_index(drop=True)
    return df


def balance_binary_dataset(
    df: pd.DataFrame,
    negative_label: int = 0,
    positive_label: int = 1,
    target_count: int = 5490,
    seed: int = 42,
    strict: bool = False,
) -> pd.DataFrame:
    """Downsample positive class to match negative class count.

    If strict is False and the dataset has fewer samples than target_count,
    the function will use the maximum possible balanced count.
    """
    rating_col = detect_rating_column(df)
    neg_df = df[df[rating_col] == negative_label]
    pos_df = df[df[rating_col] == positive_label]

    available = min(len(neg_df), len(pos_df))
    if strict and available < target_count:
        raise ValueError(
            f"Not enough samples. Expected {target_count} per class, got {available}"
        )

    effective_count = min(target_count, available)
    if effective_count < target_count:
        print(
            "Warning: Not enough samples to reach target. "
            f"Using {effective_count} per class instead of {target_count}."
        )

    neg_sample = neg_df.sample(n=effective_count, random_state=seed)
    pos_sample = pos_df.sample(n=effective_count, random_state=seed)
    balanced = pd.concat([neg_sample, pos_sample], ignore_index=True)
    return balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def preprocess_and_save(
    raw_path: str | Path,
    processed_path: str | Path,
    seed: int = 42,
    target_count: int = 5490,
    strict: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Full preprocessing pipeline: load raw data, clean, balance, and save."""
    df = pd.read_csv(raw_path)
    df = preprocess_dataframe(df)
    balanced = balance_binary_dataset(df, seed=seed, target_count=target_count, strict=strict)
    Path(processed_path).parent.mkdir(parents=True, exist_ok=True)
    balanced.to_csv(processed_path, index=False)
    rating_col = detect_rating_column(balanced)
    stats = balanced[rating_col].value_counts().to_dict()
    return balanced, {str(k): int(v) for k, v in stats.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess Vietnamese restaurant reviews.")
    parser.add_argument("--raw", required=True, help="Path to raw CSV file")
    parser.add_argument("--out", required=True, help="Path to save processed CSV")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--target",
        type=int,
        default=5490,
        help="Target samples per class after balancing",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if the dataset has fewer samples than target",
    )
    args = parser.parse_args()

    _, stats = preprocess_and_save(
        args.raw, args.out, seed=args.seed, target_count=args.target, strict=args.strict
    )
    print(f"Saved processed dataset. Label counts: {stats}")
