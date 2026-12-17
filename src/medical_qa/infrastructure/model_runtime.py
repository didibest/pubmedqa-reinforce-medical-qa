"""Local Transformers + PEFT model loading and deterministic inference."""
from __future__ import annotations

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from medical_qa.domain.prompts import build_prompt

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_base_policy():
    """Load the untouched base model for the pre-training validation metric."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype)
    model.to(_default_device())
    model.eval()
    return model, tokenizer


def load_policy(adapter_path: str, *, device: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    target_device = torch.device(device) if device else _default_device()
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype)
    base.to(target_device)
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return model, tokenizer
