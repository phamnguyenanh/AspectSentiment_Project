"""Text preprocessing utilities for Vietnamese ABSA."""
from __future__ import annotations

import re
import unicodedata
from typing import Dict


SLANG_MAP: Dict[str, str] = {
    "ko": "không",
    "k": "không",
    "hok": "không",
    "khum": "không",
    "dc": "được",
    "đc": "được",
    "r": "rồi",
    "vs": "với",
    "ntn": "như thế nào",
    "j": "gì",
}

EMOJI_MAP: Dict[str, str] = {
    "😍": "<EMOJI_SMILE>",
    "😡": "<EMOJI_ANGRY>",
    "😋": "<EMOJI_TASTY>",
    "👍": "<EMOJI_THUMBS_UP>",
    "👎": "<EMOJI_THUMBS_DOWN>",
    "😊": "<EMOJI_SMILE>",
    "😀": "<EMOJI_SMILE>",
    "😁": "<EMOJI_SMILE>",
    "😢": "<EMOJI_SAD>",
    "😭": "<EMOJI_SAD>",
    "😠": "<EMOJI_ANGRY>",
    "😤": "<EMOJI_ANGRY>",
    "❤️": "<EMOJI_HEART>",
    "❤": "<EMOJI_HEART>",
}

EMOJI_REGEX = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)

ASCII_EMOTICON_REGEX = re.compile(
    r"(:\)+|:-\)+|:\(+|:-\(+|=\)+|=\(+|\^\^|T_T|-_-)",
    flags=re.IGNORECASE,
)

REPEAT_CHAR_REGEX = re.compile(r"(.)\1{2,}", flags=re.UNICODE)


def is_only_emojis(text: str) -> bool:
    """Check if the text contains only emojis and whitespace."""
    if not text:
        return False
    stripped = EMOJI_REGEX.sub("", text)
    stripped = re.sub(r"\s+", "", stripped)
    return stripped == "" and re.sub(r"\s+", "", text) != ""


def is_only_punctuation(text: str) -> bool:
    """Check if the text contains only punctuation and whitespace."""
    if not text:
        return False
    has_punct = False
    for ch in text:
        if ch.isspace():
            continue
        if unicodedata.category(ch).startswith("P"):
            has_punct = True
            continue
        return False
    return has_punct


def is_valid_comment(text: str | None) -> bool:
    """Validate a raw comment based on length and content rules."""
    if text is None:
        return False
    stripped = str(text).strip()
    if len(stripped) < 3:
        return False
    if is_only_emojis(stripped) or is_only_punctuation(stripped):
        return False
    return True


def remove_ascii_emoticons(text: str) -> str:
    """Remove ASCII emoticons from text."""
    return ASCII_EMOTICON_REGEX.sub(" ", text)


def replace_emojis(text: str) -> str:
    """Replace emojis with special tokens to preserve sentiment signal."""
    def _replace(match: re.Match[str]) -> str:
        emoji_char = match.group(0)
        token = EMOJI_MAP.get(emoji_char, "<EMOJI_OTHER>")
        return f" {token} "

    return EMOJI_REGEX.sub(_replace, text)


def normalize_slang(text: str) -> str:
    """Normalize Vietnamese slang tokens while preserving emoji tokens."""
    tokens = re.findall(r"<EMOJI_[A-Z_]+>|\w+|[^\w\s]", text, flags=re.UNICODE)
    normalized = []
    for token in tokens:
        if token.startswith("<EMOJI_") and token.endswith(">"):
            normalized.append(token)
            continue
        if re.fullmatch(r"\w+", token, flags=re.UNICODE):
            replacement = SLANG_MAP.get(token.lower())
            normalized.append(replacement if replacement else token)
        else:
            normalized.append(token)
    return " ".join(normalized)


def reduce_repetition(text: str) -> str:
    """Reduce redundant repeated characters."""
    return REPEAT_CHAR_REGEX.sub(r"\1", text)


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace to a single space."""
    return re.sub(r"\s+", " ", text).strip()


def clean_comment(text: str | None) -> str:
    """Clean and normalize a Vietnamese restaurant review.

    Steps:
        - Validate comment
        - Remove ASCII emoticons
        - Convert emojis to tokens
        - Normalize slang
        - Reduce repeated characters
        - Normalize whitespace
    """
    if not is_valid_comment(text):
        return ""
    cleaned = str(text)
    cleaned = remove_ascii_emoticons(cleaned)
    cleaned = replace_emojis(cleaned)
    cleaned = normalize_slang(cleaned)
    cleaned = reduce_repetition(cleaned)
    cleaned = normalize_whitespace(cleaned)
    return cleaned
