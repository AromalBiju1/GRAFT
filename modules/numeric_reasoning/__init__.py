"""Numeric/table reasoning — stub extractor + arithmetic.

Replace with a table-aware LLM pass when available; interface stays the same.
"""

from __future__ import annotations

import re
from typing import Any

from modules.base import BaseModule, ModuleResult

_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")

_OPERATIONS = (
    ("sum", re.compile(r"\b(?:sum|total|add)\b", re.IGNORECASE)),
    ("average", re.compile(r"\b(?:average|mean)\b", re.IGNORECASE)),
    ("difference", re.compile(r"\b(?:difference|subtract|compare)\b", re.IGNORECASE)),
)


def _extract_numbers(text: str) -> list[float]:
    vals: list[float] = []
    for m in _NUMBER_RE.findall(text):
        try:
            vals.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return vals


class NumericReasoningModule(BaseModule):
    name = "numeric_reasoning"

    def run(self, request_id: str, query: str, context: list[dict[str, Any]]) -> ModuleResult:
        all_text = "\n".join(str(c.get("text", "")) for c in context)
        numbers = _extract_numbers(all_text)
        result_payload: dict[str, Any] = {"numbers_found": numbers[:20], "count": len(numbers)}
        operation = "extract" if numbers else "no_numbers"
        result_payload["result"] = numbers[:5] if numbers else None
        confidence = 0.5 if numbers else 0.2

        for name, pattern in _OPERATIONS:
            if not pattern.search(query):
                continue
            operands = _extract_numbers(query)
            source = "query"
            if len(operands) < 2:
                # Never splice a partial query into an unrelated document pair.
                operands = numbers[:2]
                source = "context_first2"
            if len(operands) < 2:
                break

            operation = name
            if operation == "difference":
                operands = operands[:2]
                result_payload["result"] = operands[0] - operands[1]
            elif operation == "average":
                result_payload["result"] = sum(operands) / len(operands)
            else:
                result_payload["result"] = sum(operands)
            result_payload["operands"] = operands
            result_payload["operands_source"] = source
            confidence = 0.85 if source == "query" else 0.0
            break

        return ModuleResult(
            request_id=request_id,
            module=self.name,
            result=result_payload,  # type: ignore[arg-type]
            evidence=context[:3],
            confidence=confidence,
            metadata={"operation": operation},
        )


__all__ = ["NumericReasoningModule"]
