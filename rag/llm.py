"""Answer generation. Uses Claude when a key is set, else an offline extractive fallback."""
from __future__ import annotations
import os
import re
from .retriever import Hit

SYSTEM = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite sources like [1], [2]. If the context does not contain the answer, "
    "say you could not find it in the documents. Be concise."
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(f"[{i+1}] ({h.chunk.doc}) {h.chunk.text}" for i, h in enumerate(hits))
    return f"Context:\n{ctx}\n\nQuestion: {question}"


def extractive_answer(question: str, hits: list[Hit], n: int = 2) -> str:
    """Pick the sentences that overlap most with the question."""
    q_words = set(re.findall(r"\w+", question.lower()))
    scored = []
    for i, h in enumerate(hits):
        for s in re.split(r"(?<=[.!?])\s+", h.chunk.text):
            overlap = len(q_words & set(re.findall(r"\w+", s.lower())))
            scored.append((overlap, i, s.strip()))
    scored.sort(key=lambda t: -t[0])
    best = [t for t in scored[:n] if t[0] > 0]
    if not best:
        return "I could not find an answer to that in the uploaded documents."
    return " ".join(f"{s} [{i+1}]" for _, i, s in best)


def generate(question: str, hits: list[Hit], api_key: str | None = None,
             model: str = "claude-sonnet-5-5") -> tuple[str, str]:
    """Returns (answer, mode) where mode is 'claude' or 'offline'."""
    if not hits:
        return "I could not find an answer to that in the uploaded documents.", "offline"
    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return extractive_answer(question, hits), "offline"
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model=model, max_tokens=600, system=SYSTEM,
            messages=[{"role": "user", "content": build_prompt(question, hits)}],
        )
        return "".join(b.text for b in msg.content if b.type == "text"), "claude"
    except Exception as e:  # network/key problems -> graceful fallback
        return extractive_answer(question, hits) + f"\n\n(LLM unavailable: {e})", "offline"
