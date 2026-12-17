"""PubMedQA acquisition and deterministic stratified partitioning."""

from __future__ import annotations

import random

from datasets import load_dataset

from medical_qa.domain.labels import normalize_label


def load_splits(seed: int = 42) -> tuple[list[dict], list[dict], list[dict]]:
    dataset = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    rows = [dict(row) for row in dataset]
    groups: dict[str, list[dict]] = {"yes": [], "no": [], "maybe": []}
    for row in rows:
        label = normalize_label(row.get("final_decision"))
        if label in groups:
            row["context_text"] = " ".join(row["context"].get("contexts", []))
            groups[label].append(row)
    rng = random.Random(seed)
    train, validation, test = [], [], []
    for label_rows in groups.values():
        rng.shuffle(label_rows)
        n = len(label_rows)
        n_train = int(n * 0.70)
        n_validation = int(n * 0.15)
        train.extend(label_rows[:n_train])
        validation.extend(label_rows[n_train:n_train + n_validation])
        test.extend(label_rows[n_train + n_validation:])
    for partition in (train, validation, test):
        rng.shuffle(partition)
    return train, validation, test
