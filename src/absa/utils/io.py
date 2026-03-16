"""I/O utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def ensure_parent_dir(path: str | Path) -> None:
    """Ensure the parent directory exists."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries."""
    records: List[Dict[str, Any]] = []
    file_path = Path(path)
    if not file_path.exists():
        return records
    with file_path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def write_jsonl_line(path: str | Path, record: Dict[str, Any]) -> None:
    """Append a single JSONL record to file."""
    ensure_parent_dir(path)
    with Path(path).open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()


def write_jsonl_lines(path: str | Path, records: Iterable[Dict[str, Any]]) -> None:
    """Append multiple JSONL records to file and flush."""
    ensure_parent_dir(path)
    with Path(path).open("a", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()


def write_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> None:
    """Write an iterable of JSONL records to file."""
    ensure_parent_dir(path)
    with Path(path).open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
