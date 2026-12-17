"""Local Transformers + PEFT model loading and deterministic inference."""

from __future__ import annotations

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from medical_qa.domain.prompts import build_prompt

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def load_base_policy():
    """Load the untouched base model for the pre-training validation metric."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype)
    model.eval()
    return model, tokenizer


def load_policy(adapter_path: str, *, device: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    if device:
        model.to(device)
    return model, tokenizer


@torch.inference_mode()
def predict(model, tokenizer, question: str, context: str, max_new_tokens: int = 12) -> str:
    prompt = build_prompt(question, context)
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    result = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
    )
    answer = tokenizer.decode(result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return answer.strip()
