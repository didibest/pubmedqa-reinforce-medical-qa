"""One-factor-at-a-time validation experiments and one final test pass."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

from medical_qa.application.reinforce import TrainConfig, evaluate, release_policy, train_trial
from medical_qa.domain.metrics import label_counts
from medical_qa.infrastructure.pubmedqa import load_splits
from medical_qa.infrastructure.model_runtime import BASE_MODEL_ID, load_base_policy


def run(output_dir: str = "outputs", push_to_hub: str | None = None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, validation, test = load_splits()
    print("Split sizes:", {"train": len(train), "validation": len(validation), "test": len(test)})
    print("Train labels:", label_counts(train))
    print("Validation labels:", label_counts(validation))
    print("Test labels:", label_counts(test))
    baseline_config = TrainConfig()
    base_model, base_tokenizer = load_base_policy()
    before_metrics = evaluate(base_model, base_tokenizer, validation, baseline_config.max_new_tokens)
    print(f"Untouched base validation accuracy: {before_metrics['accuracy']:.4f}")
    release_policy(base_model, base_tokenizer)
    trials = [
        ("baseline", baseline_config),
        ("learning_rate_5e-5", replace(baseline_config, learning_rate=5e-5)),
        ("lora_rank_16", replace(baseline_config, lora_rank=16)),
    ]
    log_rows, histories = [], {}
    for name, config in trials:
        print(f"\nTrial {name}: {config.as_dict()}")
        model, tokenizer, history = train_trial(train, config)
        metrics = evaluate(model, tokenizer, validation, config.max_new_tokens)
        histories[name] = history
        log_rows.append({"experiment": name, **config.as_dict(), "validation_accuracy": metrics["accuracy"],
                         "validation_correct": metrics["correct"], "validation_count": metrics["count"]})
        print(f"Validation accuracy: {metrics['accuracy']:.4f}")
        release_policy(model, tokenizer)
    best_row = max(log_rows, key=lambda item: item["validation_accuracy"])
    best_name, best_config = next((n, c) for n, c in trials if n == best_row["experiment"])
    print(f"\nSelected by validation only: {best_name}")

    # Reinitialize and train the selected setup once more before the single test evaluation.
    adapter_dir = out / "best_adapter"
    model, tokenizer, final_history = train_trial(train, best_config, str(adapter_dir))
    final_validation = evaluate(model, tokenizer, validation, best_config.max_new_tokens)
    test_metrics = evaluate(model, tokenizer, test, best_config.max_new_tokens)
    print(f"\nFinal test accuracy (single evaluation): {test_metrics['accuracy']:.4f} "
          f"({test_metrics['correct']}/{test_metrics['count']})")
    examples = test_metrics["predictions"][:5]
    summary = {
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "best_experiment": best_name, "best_config": best_config.as_dict(),
        "before_validation": {k: before_metrics[k] for k in ("accuracy", "correct", "count")},
        "after_validation": {k: final_validation[k] for k in ("accuracy", "correct", "count")},
        "test_once": {k: test_metrics[k] for k in ("accuracy", "correct", "count")},
        "five_test_examples": examples,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "reward_history.json").write_text(
        json.dumps({"experiments": histories, "final_retrain": final_history}, indent=2), encoding="utf-8")
    with (out / "experiments.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(log_rows[0]))
        writer.writeheader()
        writer.writerows(log_rows)
    model_card = f"""---
base_model: {BASE_MODEL_ID}
library_name: peft
pipeline_tag: text-generation
tags:
  - pubmedqa
  - reinforcement-learning
  - lora
  - medical-research
---

# PubMedQA REINFORCE adapter

Educational adapter trained on the labeled `pqa_labeled` split of PubMedQA with REINFORCE and the assignment's binary exact-label reward (1 for correct, 0 otherwise). The data was split into train/validation/test partitions with seed 42; training variants were selected using validation accuracy.

## Validation and test measurements

- Base model validation accuracy before training: {summary['before_validation']['accuracy']:.4f}
- Selected adapter validation accuracy after retraining: {summary['after_validation']['accuracy']:.4f}
- Test accuracy, evaluated once: {summary['test_once']['accuracy']:.4f} ({summary['test_once']['correct']}/{summary['test_once']['count']})
- Selected configuration: `{json.dumps(best_config.as_dict(), sort_keys=True)}`

## Intended use and limitations

This model predicts a research evidence label (`yes`, `no`, or `maybe`) from a question and supplied paper context. It is for coursework and research demonstration only. It is not a medical device and must not be used to diagnose, treat, or make clinical decisions. The compact label set, dataset size, and model capacity limit reliability.

## Use

Load this adapter with PEFT on top of `{BASE_MODEL_ID}`. The companion project includes a local Streamlit app and the exact inference prompt.
"""
    (adapter_dir / "README.md").write_text(model_card, encoding="utf-8")
    print("\nBefore/after validation:", summary["before_validation"], "->", summary["after_validation"])
    for i, example in enumerate(examples, start=1):
        print(f"Example {i}: gold={example['reference']} reward={example['reward']} "
              f"prediction={example['prediction'][:160]!r}")
    if push_to_hub:
        from huggingface_hub import HfApi
        hub = HfApi()
        hub.create_repo(repo_id=push_to_hub, repo_type="model", private=False, exist_ok=True)
        hub.upload_folder(repo_id=push_to_hub, repo_type="model", folder_path=str(adapter_dir))
        print("Published adapter:", f"https://huggingface.co/{push_to_hub}")
    release_policy(model, tokenizer)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--push-to-hub")
    args = parser.parse_args()
    run(args.output_dir, args.push_to_hub)
