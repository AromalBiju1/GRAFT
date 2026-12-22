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
        assert isinstance(result.result, dict)
        assert 1200.0 in result.result["numbers_found"]
        assert 1500.0 in result.result["numbers_found"]
        assert result.result["count"] >= 2

    def test_sum_query_returns_sum(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "what is the total", NUMERIC_CONTEXT)
        assert isinstance(result.result, dict)
        assert result.metadata["operation"] == "sum"
        assert result.result["result"] == sum(result.result["numbers_found"])

    def test_average_query_returns_mean(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "what is the average", NUMERIC_CONTEXT)
        assert isinstance(result.result, dict)
        assert result.metadata["operation"] == "average"
        numbers = result.result["numbers_found"]
        assert result.result["result"] == pytest.approx(sum(numbers) / len(numbers))

    def test_difference_query_returns_subtraction(self) -> None:
        context = [passage("a", "Revenue was 1200 and costs were 900.", 0.9)]
        result = NumericReasoningModule()(REQUEST_ID, "what is the difference", context)
        assert isinstance(result.result, dict)
        assert result.metadata["operation"] == "difference"
        assert result.result["result"] == 1200.0 - 900.0
        assert result.result["operands"] == [1200.0, 900.0]

    def test_no_numbers_yields_no_numbers_operation(self) -> None:
        result = NumericReasoningModule()(
            REQUEST_ID, "what is the total", [passage("a", "no digits here", 0.9)]
        )
        assert isinstance(result.result, dict)
        assert result.metadata["operation"] == "no_numbers"
        assert result.confidence <= 0.2
        assert result.result["result"] is None

    def test_result_payload_has_the_documented_keys(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "total", NUMERIC_CONTEXT).result
        assert {"numbers_found", "count", "result"} <= set(result)

    @pytest.mark.parametrize("word", ["assume", "shown", "consumer", "address", "meaning"])
    def test_no_standalone_keyword(self, word: str) -> None:
        result = NumericReasoningModule()(REQUEST_ID, f"What is {word}?", NUMERIC_CONTEXT)
        assert isinstance(result.result, dict)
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
        assert isinstance(result.result, dict)
        assert result.metadata["operation"] == operation
        assert result.result["result"] == expected
        assert result.result["operands"] == ([3, 8] if operation == "difference" else [3, 8, 7])
        assert result.result["operands_source"] == "query"
        assert not result.evidence
        assert result.confidence == 0.85

    @pytest.mark.parametrize(
        ("operation", "expected"), [("sum", 2700), ("average", 1350), ("difference", -300)]
    )
    @pytest.mark.parametrize("suffix", ["", " 99"])
    def test_context_fallback(self, operation: str, expected: float, suffix: str) -> None:
        query = operation + suffix
        context = [*NUMERIC_CONTEXT, passage("extra", "Unrelated value 500.", 0.7)]
        result = NumericReasoningModule()(REQUEST_ID, query, context)
        assert isinstance(result.result, dict)
        assert result.metadata["operation"] == operation
        assert result.result["operands"] == [1200, 1500]
        assert result.result["operands_source"] == "context_first2"
        assert result.result["result"] == expected
        assert result.confidence == 0
        assert result.evidence == NUMERIC_CONTEXT
        answer = synthesize(REQUEST_ID, query, context, [result])
        assert answer["answer"] == NUMERIC_CONTEXT[0]["text"]

    def test_partial_inputs_are_not_combined(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "add 7", [passage("a", "9", 0.9)])
        assert isinstance(result.result, dict)
        assert result.metadata["operation"] == "extract"
        assert "operands_source" not in result.result

    def test_query_without_context(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "total 1,200 and 3", [])
        assert isinstance(result.result, dict)
        assert result.result["result"] == 1203
        assert result.result["operands_source"] == "query"

    def test_numbers_with_thousands_separators_are_parsed(self) -> None:
        context = [passage("a", "The total was 1,200 and the other was 1,500.", 0.9)]
        result = NumericReasoningModule()(REQUEST_ID, "sum", context)
        assert isinstance(result.result, dict)
        assert 1200.0 in result.result["numbers_found"]
        assert 1500.0 in result.result["numbers_found"]

    def test_sum_excludes_years_from_operands(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "what is the total revenue", NUMERIC_CONTEXT)

        assert isinstance(result.result, dict)
        assert result.result["result"] == 2700.0
        assert result.result["numbers_found"] == [1200.0, 1500.0]
        assert result.metadata["excluded_years"] == 2

    def test_difference_uses_entities_in_query_order(self) -> None:
        context = [passage("a", "Costs were 900 and revenue was 1200.", 0.9)]
        result = NumericReasoningModule()(
            REQUEST_ID,
            "what is the difference between revenue and costs",
            context,
        )

        assert isinstance(result.result, dict)
        assert result.metadata["operation"] == "difference"
        assert result.result["result"] == 300.0
        assert result.result["operands"] == [1200.0, 900.0]

    def test_currency_and_magnitude_are_normalized(self) -> None:
        context = [passage("a", "Revenue was $1.2 million in 2023 and $300,000 in 2024.", 0.9)]
        result = NumericReasoningModule()(REQUEST_ID, "what is the total revenue", context)

        assert isinstance(result.result, dict)
        assert result.result["result"] == 1_500_000.0
        assert result.result["unit"] == "$"
        assert result.result["formatted"] == "$1,500,000"

    def test_label_match_keeps_all_contributing_values(self) -> None:
        context = [passage("a", "Revenue was 10. Revenue was 20. Revenue was 30.", 0.9)]
        result = NumericReasoningModule()(REQUEST_ID, "total revenue", context)
        assert isinstance(result.result, dict)
        assert result.result["result"] == 60
        assert result.result["operands_source"] == "context_matched"
        assert result.confidence >= 0.8

    def test_table_column_is_summed(self) -> None:
        table = "| Year | Revenue | Costs |\n| 2023 | 100 | 40 |\n| 2024 | 200 | 60 |"
        result = NumericReasoningModule()(
            REQUEST_ID,
            "what is the total revenue",
            [passage("table", table, 0.9)],
        )

        assert isinstance(result.result, dict)
        assert result.result["result"] == 300.0
        assert result.result["numbers_found"] == [100.0, 200.0]
        assert result.metadata["table_used"] is True

    def test_percentage_change_uses_two_revenue_values(self) -> None:
        context = [passage("a", "Revenue grew from 100 in 2023 to 125 in 2024.", 0.9)]
        result = NumericReasoningModule()(
            REQUEST_ID,
            "what is the percentage increase in revenue",
            context,
        )

        assert isinstance(result.result, dict)
        assert result.metadata["operation"] == "percent_change"
        assert result.result["result"] == pytest.approx(25.0)
        assert result.result["unit"] == "%"

    def test_evidence_only_contains_contributing_chunks(self) -> None:
        context = [
            passage("revenue", "Revenue was 1200.", 0.9),
            passage("filler", "The archive contains 999 unrelated records.", 0.8),
        ]
        result = NumericReasoningModule()(REQUEST_ID, "what is the total revenue", context)

        assert [item["chunk_id"] for item in result.evidence] == ["revenue"]

    def test_reference_numbers_are_not_aggregated(self) -> None:
        context = [passage("a", "Module 2 has 13 questions. Revenue was 1200.", 0.9)]
        result = NumericReasoningModule()(REQUEST_ID, "what is the total revenue", context)

        assert isinstance(result.result, dict)
        assert result.result["result"] == 1200.0
        assert result.result["numbers_found"] == [1200.0]

    def test_to_dict_matches_contract(self) -> None:
        result = NumericReasoningModule()(REQUEST_ID, "total", NUMERIC_CONTEXT)
        assert_common_output(result, REQUEST_ID, "numeric_reasoning")

    def test_rejects_invalid_query(self) -> None:
        with pytest.raises(ValueError):
            NumericReasoningModule()(REQUEST_ID, "", NUMERIC_CONTEXT)
