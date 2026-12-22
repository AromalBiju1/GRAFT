"""Tests for the numeric/table reasoning specialist module (§7.3)."""

from __future__ import annotations

import pytest

from generation import synthesize
from modules.numeric_reasoning import NumericReasoningModule
from tests.modules_helpers import assert_common_output, passage

REQUEST_ID = "req_001"
NUMERIC_CONTEXT = [passage("a", "Revenue was 1200 in 2023 and 1500 in 2024.", 0.9)]


class TestNumericReasoning:
    def test_extracts_numbers_from_context(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "extract the figures", NUMERIC_CONTEXT)
        assert 1200.0 in result.result["numbers_found"]
        assert 1500.0 in result.result["numbers_found"]
        assert result.result["count"] >= 2

    @pytest.mark.parametrize("word", ["assume", "shown", "consumer", "address", "meaning"])
    def test_no_standalone_keyword(self, word: str) -> None:
        result = NumericReasoningModule()(REQUEST_ID, f"What is {word}?", NUMERIC_CONTEXT)
        assert result.metadata["operation"] == "extract"
        assert "operands_source" not in result.result

    @pytest.mark.parametrize(
        ("keyword", "operation", "expected"),
        [
            ("SUM", "sum", 18),
            ("total", "sum", 18),
            ("add", "sum", 18),
            ("average", "average", 6),
            ("mean", "average", 6),
            ("difference", "difference", -5),
            ("subtract", "difference", -5),
            ("compare", "difference", -5),
        ],
    )
    def test_query_operands(self, keyword: str, operation: str, expected: int) -> None:
        query = f"{keyword}: 3, 8 and 7?"
        result = NumericReasoningModule()(REQUEST_ID, query, NUMERIC_CONTEXT)
        assert result.metadata["operation"] == operation
        assert result.result["result"] == expected
        assert result.result["operands"] == ([3, 8] if operation == "difference" else [3, 8, 7])
        assert result.result["operands_source"] == "query"
        assert result.confidence == 0.85

    @pytest.mark.parametrize(
        ("operation", "expected"), [("sum", 3223), ("average", 1611.5), ("difference", -823)]
    )
    @pytest.mark.parametrize("suffix", ["", " 99"])
    def test_context_fallback(self, operation: str, expected: float, suffix: str) -> None:
        query = operation + suffix
        result = NumericReasoningModule()(REQUEST_ID, query, NUMERIC_CONTEXT)
        assert result.metadata["operation"] == operation
        assert result.result["operands"] == [1200, 2023]
        assert result.result["operands_source"] == "context_first2"
        assert result.result["result"] == expected
        assert result.confidence == 0
        answer = synthesize(REQUEST_ID, query, NUMERIC_CONTEXT, [result])
        assert answer["answer"] == NUMERIC_CONTEXT[0]["text"]

    def test_partial_inputs_are_not_combined(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "add 7", [passage("a", "9", 0.9)])
        assert result.metadata["operation"] == "extract"
        assert "operands_source" not in result.result

    def test_difference_query_returns_subtraction(self) -> None:
        context = [passage("a", "Revenue was 1200 and costs were 900.", 0.9)]
        result = NumericReasoningModule()(REQUEST_ID, "what is the difference", context)
        assert result.metadata["operation"] == "difference"
        assert result.result["result"] == 1200.0 - 900.0
        assert result.result["operands"] == [1200.0, 900.0]

    def test_no_numbers_yields_no_numbers_operation(self) -> None:
        result = NumericReasoningModule()(
            REQUEST_ID, "what is the total", [passage("a", "no digits here", 0.9)]
        )
        assert result.metadata["operation"] == "no_numbers"
        assert result.confidence <= 0.2
        assert result.result["result"] is None

    def test_result_payload_has_the_documented_keys(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "total", NUMERIC_CONTEXT).result
        assert {"numbers_found", "count", "result"} <= set(result)

    def test_query_without_context(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "total 1,200 and 3", [])
        assert result.result["result"] == 1203
        assert result.result["operands_source"] == "query"

    def test_numbers_with_thousands_separators_are_parsed(self) -> None:
        context = [passage("a", "The total was 1,200 and the other was 1,500.", 0.9)]
        result = NumericReasoningModule()(REQUEST_ID, "sum", context)
        assert 1200.0 in result.result["numbers_found"]
        assert 1500.0 in result.result["numbers_found"]

    def test_to_dict_matches_contract(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "total", NUMERIC_CONTEXT)
        assert_common_output(result, REQUEST_ID, "numeric_reasoning")

    def test_rejects_invalid_query(self) -> None:
        with pytest.raises(ValueError):
            NumericReasoningModule()(REQUEST_ID, "", NUMERIC_CONTEXT)
