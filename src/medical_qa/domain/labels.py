"""Label parsing and the assignment's fixed binary reward."""

from __future__ import annotations

import re
from typing import Any

LABELS = ("yes", "no", "maybe")
_LABEL_PATTERN = re.compile(r"\b(yes|no|maybe)\b", flags=re.IGNORECASE)
_FINAL_LABEL_PATTERN = re.compile(r"^\s*(?:final answer\s*:\s*)?(yes|no|maybe)\b", flags=re.IGNORECASE)


def normalize_label(value: Any) -> str | None:
    """Return a canonical label from a generated answer or gold label."""
    if value is None:
        return None
    match = _LABEL_PATTERN.search(str(value).strip())
    return match.group(1).lower() if match else None


def exact_label_reward(prediction: Any, reference: Any) -> float:
    """Assignment reward: 1 for a correct final label and 0 otherwise."""
    match = _FINAL_LABEL_PATTERN.search(str(prediction or ""))
    predicted_label = match.group(1).lower() if match else None
    return float(predicted_label is not None and predicted_label == normalize_label(reference))
