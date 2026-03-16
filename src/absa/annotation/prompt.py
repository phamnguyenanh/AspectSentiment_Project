"""Prompt templates for ABSA annotation."""
from __future__ import annotations

from typing import Dict, List


ASPECTS: List[str] = ["food", "price", "service", "ambience", "overall"]


def build_annotation_prompt(review_text: str) -> str:
    """Build a deterministic prompt for LLM-based ABSA labeling."""
    return f"""You label Vietnamese restaurant reviews for ABSA.

Aspects:
food, price, service, ambience, overall

Labels:
pos, neu, neg, none

Rule:
If an aspect is not mentioned, use "none".

Return ONLY valid JSON with exactly these five keys.
Do NOT include the review text or any extra fields.

Example:
Review: Đồ ăn ngon nhưng phục vụ chậm
JSON: {{"food":"pos","price":"none","service":"neg","ambience":"none","overall":"neu"}}

Review: {review_text}
JSON:
"""


def build_batch_prompt(reviews: List[Dict[str, str]]) -> str:
    """Build a deterministic batch prompt for ABSA labeling.

    Each review dict must contain keys: id, comment.
    """
    items = "\n".join([f"- id: {r['id']}\n  review: {r['comment']}" for r in reviews])
    return f"""You label Vietnamese restaurant reviews for ABSA.

Aspects:
food, price, service, ambience, overall

Labels:
pos, neu, neg, none

Rule:
If an aspect is not mentioned, use "none".

Return ONLY a valid JSON array. Each item must include exactly these keys:
id, food, price, service, ambience, overall
Do NOT include the review text or any extra fields.

Batch reviews:
{items}

JSON array:
"""
