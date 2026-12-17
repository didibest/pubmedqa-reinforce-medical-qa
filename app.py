"""Streamlit UI for a locally loaded PubMedQA policy adapter."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medical_qa.domain.labels import normalize_label  # noqa: E402
from medical_qa.infrastructure.model_runtime import load_policy, predict  # noqa: E402

st.set_page_config(page_title="PubMedQA Research Classifier", page_icon="🧪", layout="centered")
st.title("PubMedQA Research Classifier")
st.caption("A research-paper evidence labeler trained with a binary REINFORCE reward.")
st.info("Educational research demo only. Not for diagnosis, treatment, or other clinical decisions.")

adapter_source = os.environ.get("MEDICAL_QA_ADAPTER", "").strip()
if not adapter_source:
    st.warning("Set MEDICAL_QA_ADAPTER to a trained adapter folder or Hugging Face adapter ID, then restart.")
    st.stop()


@st.cache_resource(show_spinner="Loading the trained model...")
def get_model(source: str):
    return load_policy(source)


question = st.text_area("Research question", placeholder="Does intervention X improve outcome Y?")
context = st.text_area("Paper context", height=220, placeholder="Paste the relevant abstract or study evidence.")
if st.button("Classify evidence", type="primary", disabled=not (question.strip() and context.strip())):
    try:
        model, tokenizer = get_model(adapter_source)
        with st.spinner("Generating a label locally..."):
            raw = predict(model, tokenizer, question, context)
        label = normalize_label(raw)
        if label:
            st.success(f"Research evidence label: **{label.upper()}**")
        else:
            st.warning("The model did not return a valid label. Try a shorter context.")
        with st.expander("Raw model response"):
            st.write(raw or "(empty response)")
    except Exception as exc:
        st.error(f"Could not load or run the trained adapter: {exc}")
