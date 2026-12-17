"""A minimal REINFORCE trainer using the assignment's binary reward."""

from __future__ import annotations

import gc
import random
from dataclasses import asdict, dataclass

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from medical_qa.domain.labels import exact_label_reward
from medical_qa.domain.prompts import build_prompt
from medical_qa.infrastructure.model_runtime import BASE_MODEL_ID


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 1e-4
    lora_rank: int = 8
    temperature: float = 0.8
    max_new_tokens: int = 8
    max_steps: int = 40
    seed: int = 42

    def as_dict(self):
        return asdict(self)


def _format_prompt(tokenizer, row: dict) -> str:
    prompt = build_prompt(row["question"], row["context_text"][:2400])
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return prompt


def _load_trainable_policy(rank: int):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype)
    base.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(base, LoraConfig(
        r=rank, lora_alpha=rank * 2, lora_dropout=0.05,
        target_modules=target_modules, task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False
    return model, tokenizer


def evaluate(model, tokenizer, rows: list[dict], max_new_tokens: int = 8) -> dict:
    model.eval()
    correct = 0
    predictions = []
    with torch.inference_mode():
        for row in rows:
            prompt = _format_prompt(tokenizer, row)
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
            output = model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
            text = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            reward = exact_label_reward(text, row["final_decision"])
            correct += int(reward)
            predictions.append({"question": row["question"], "context": row["context_text"],
                                "reference": row["final_decision"], "prediction": text,
                                "reward": int(reward)})
    return {"accuracy": correct / max(1, len(rows)), "correct": correct, "count": len(rows),
            "predictions": predictions}


def train_trial(rows: list[dict], config: TrainConfig, output_dir: str | None = None,
                on_step=None):
    """Train one fresh LoRA policy; returns model, tokenizer, and episode log."""
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    model, tokenizer = _load_trainable_policy(config.lora_rank)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=config.learning_rate)
    model.train()
    baseline = 0.0
    history = []
    for step in range(config.max_steps):
        row = rows[step % len(rows)]
        prompt = _format_prompt(tokenizer, row)
        prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=True,
                               max_length=1024).input_ids.to(model.device)
        with torch.no_grad():
            sampled = model.generate(
                input_ids=prompt_ids, max_new_tokens=config.max_new_tokens,
                do_sample=True, temperature=config.temperature, top_p=0.95,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        completion_ids = sampled[:, prompt_ids.shape[1]:]
        if completion_ids.shape[1] == 0:
            completion_ids = torch.tensor([[tokenizer.eos_token_id]], device=model.device)
        generated_text = tokenizer.decode(completion_ids[0], skip_special_tokens=True)
        reward = exact_label_reward(generated_text, row["final_decision"])

        full_ids = torch.cat((prompt_ids, completion_ids), dim=1)
        output = model(input_ids=full_ids)
        response_logits = output.logits[:, prompt_ids.shape[1] - 1:-1, :].float()
        response_labels = completion_ids
        token_log_probs = torch.log_softmax(response_logits, dim=-1).gather(
            -1, response_labels.unsqueeze(-1)
        ).squeeze(-1)
        log_probability = token_log_probs.mean()
        advantage = torch.tensor(reward - baseline, dtype=log_probability.dtype,
                                 device=log_probability.device)
        loss = -advantage * log_probability
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optimizer.step()
        baseline = 0.9 * baseline + 0.1 * reward
        entry = {"step": step + 1, "reward": int(reward), "running_reward": baseline,
                 "loss": float(loss.detach().cpu())}
        history.append(entry)
        if on_step:
            on_step(entry)
    if output_dir:
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
    return model, tokenizer, history


def release_policy(model, tokenizer):
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
