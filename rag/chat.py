"""Helpers for contextual chat, source highlighting, and Markdown export."""
from __future__ import annotations

import html
import re
from collections.abc import Mapping, Sequence


def rewrite_followup(question: str, history: Sequence[Mapping[str, object]]) -> str:
    """Add the previous user question as context for follow-up retrieval."""
    if not history:
        return question
    previous = next(
        (str(turn.get("content", "")).strip() for turn in reversed(history)
         if turn.get("role") == "user" and str(turn.get("content", "")).strip()),
        "",
    )
    if not previous:
        return question
    previous_answer = next(
        (str(turn.get("content", "")).strip() for turn in reversed(history)
         if turn.get("role") == "assistant" and str(turn.get("content", "")).strip()),
        "",
    )
    context = f"Previous question: {previous}"
    if previous_answer:
        context += f" Previous answer: {previous_answer[:300]}"
    return f"{question.strip()} (context: {context})"


def highlight_terms(text: str, question: str) -> str:
    """Escape a passage and wrap exact question words in safe mark tags."""
    terms = sorted(set(re.findall(r"\w+", question, flags=re.UNICODE)), key=len, reverse=True)
    if not terms:
        return html.escape(text)
    escaped_text = html.escape(text)
    escaped_terms = [html.escape(term) for term in terms]
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(term) for term in escaped_terms) + r")\b", re.I
    )
    return pattern.sub(lambda match: f"<mark>{match.group(0)}</mark>", escaped_text)


def export_chat(history: Sequence[Mapping[str, object]]) -> str:
    """Format chat turns and cited source metadata as Markdown."""
    lines = ["# DocuMind chat export", ""]
    for turn in history:
        role = str(turn.get("role", ""))
        if role not in {"user", "assistant"}:
            continue
        lines.extend([f"## {'You' if role == 'user' else 'DocuMind'}", "",
                      str(turn.get("content", "")), ""])
        sources = turn.get("sources", [])
        if role == "assistant" and isinstance(sources, list) and sources:
            lines.extend(["### Sources", ""])
            for index, source in enumerate(sources, 1):
                if isinstance(source, Mapping):
                    lines.append(
                        f"[{index}] {source.get('doc', 'Unknown document')} "
                        f"(chunk {source.get('chunk', '?')})"
                    )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
