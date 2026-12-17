"""Small, dependency-free metrics used by notebook and training workflow."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from medical_qa.domain.labels import normalize_label


def accuracy(predictions: Iterable[str | None], references: Iterable[str]) -> float:
    pairs = list(zip(predictions, references))
    return sum(normalize_label(p) == normalize_label(r) for p, r in pairs) / max(1, len(pairs))


def label_counts(rows: list[dict]) -> dict[str, int]:
    counts = Counter(normalize_label(row.get("final_decision")) for row in rows)
    return {label: counts.get(label, 0) for label in ("yes", "no", "maybe")}
