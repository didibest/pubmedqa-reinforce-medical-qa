"""Prompt construction for evidence-grounded PubMedQA classification."""

def build_prompt(question: str, context: str) -> str:
    return (
        "Classify the research evidence for the question using only the supplied context. "
        "Return exactly one label: yes, no, or maybe. Do not give medical advice.\n\n"
        f"Question: {question.strip()}\n\n"
        f"Context: {context.strip()}\n\n"
        "Final answer:"
    )
