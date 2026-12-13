"""Tests for the router: complexity classification, depth mapping, and gating.

The router is the gating component -- every downstream module depends on its
depth and activation decisions -- so these tests pin the behaviours the rest of
the pipeline relies on.
"""

from __future__ import annotations

import pytest

from config import settings
from router import (
    AVAILABLE_MODULES,
    COMPLEXITY_TO_DEPTH,
    RoutingDecision,
    classify,
    complexity_score,
    route,
)

SIMPLE_QUERIES = [
    "What is the capital?",
    "What is the capital of France?",
    "Summarize the document",
    "What are the main conclusions?",
]

MODERATE_QUERIES = [
    "Compare the two policies",
    "What is the difference between TCP and UDP?",
    "What is the total revenue in 2024?",
]

COMPLEX_QUERIES = [
    "Compare the two documents and explain every difference in detail",
    "Summarize the section and explain the differences between the two policies",
    "Compare A and B across all documents and explain differences",
]


def _zebra_query(
    *, words: int | None = None, longest_below: float | None = None, max_words: int = 200
) -> str:
    """Build a neutral query of padding words that carry no hint keywords.

    The score is therefore driven purely by the length signal, which lets the
    confidence tests probe either side of a threshold without hardcoding fragile
    example sentences. Pass ``words`` for an exact length, or ``longest_below``
    for the longest query whose score is still under that value.
    """
    filler = "zebra"
    if words is not None:
        return " ".join([filler] * words)
    best = ""
    for n in range(1, max_words + 1):
        candidate = " ".join([filler] * n)
        if longest_below is not None and complexity_score(candidate) >= longest_below:
            break
        best = candidate
    if not best:  # pragma: no cover - the filler always scores above 0
        raise AssertionError("could not build a neutral query")
    return best


class TestClassify:
    @pytest.mark.parametrize("query", SIMPLE_QUERIES)
    def test_short_factual_queries_are_simple(self, query: str) -> None:
        assert classify(query)[0] == "simple"

    @pytest.mark.parametrize("query", MODERATE_QUERIES)
    def test_mid_length_queries_are_moderate(self, query: str) -> None:
        assert classify(query)[0] == "moderate"

    @pytest.mark.parametrize("query", COMPLEX_QUERIES)
    def test_multi_clause_comparisons_are_complex(self, query: str) -> None:
        assert classify(query)[0] == "complex"

    def test_confidence_falls_as_score_approaches_a_threshold(self) -> None:
        # Confidence is the distance to the nearest threshold, so within one
        # tier the router is least sure about the query sitting just under the
        # boundary and most sure about the one far from it.
        pairs = sorted((complexity_score(q), classify(q)[1]) for q in SIMPLE_QUERIES)
        for (_, clear_conf), (_, boundary_conf) in zip(pairs, pairs[1:], strict=False):
            assert boundary_conf <= clear_conf

    def test_boundary_query_is_less_confident_than_a_clear_one(self) -> None:
        near = _zebra_query(longest_below=settings.router_threshold_simple)
        far = _zebra_query(words=2)
        assert complexity_score(near) > complexity_score(far)
        assert classify(near)[0] == classify(far)[0] == "simple"
        assert classify(near)[1] < classify(far)[1]

    def test_confidence_is_within_bounds_for_every_tier(self) -> None:
        """Keep confidence within zero and one for every complexity tier."""
        for query in SIMPLE_QUERIES + MODERATE_QUERIES + COMPLEX_QUERIES:
            label, confidence = classify(query)
            assert label in ("simple", "moderate", "complex")
            assert 0.0 <= confidence <= 1.0

    @pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
    def test_route_empty_query_raises(self, bad: str) -> None:
        """Reject empty and whitespace-only queries when routing."""
        with pytest.raises(ValueError):
            route(bad)

    @pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
    def test_empty_query_raises(self, bad: str) -> None:
        """The classifier rejects the same inputs as the router.

        Kept separate from the router test above: ``classify`` raising is a
        distinct contract from ``route`` raising, and route calls classify, so
        a regression in one would otherwise hide a regression in the other.
        """
        with pytest.raises(ValueError):
            classify(bad)

    def test_non_string_query_raises(self) -> None:
        """Reject non-string input before classifying a query."""
        with pytest.raises(ValueError):
            classify(None)  # type: ignore[arg-type]

    def test_score_is_normalised(self) -> None:
        for query in SIMPLE_QUERIES + COMPLEX_QUERIES:
            assert 0.0 <= complexity_score(query) <= 1.0


class TestDepthMapping:
    """The gating contract: simple queries must retrieve shallowly.

    Regression guard. ``settings.default_retrieval_depth`` used to override this
    map, which sent simple queries to depth 1 -- i.e. the opposite of shallow
    retrieval, and the reason the router appeared to do nothing.
    """

    def test_simple_maps_to_depth_0(self) -> None:
        for query in SIMPLE_QUERIES:
            assert route(query).retrieval_depth == 0, query

    def test_moderate_maps_to_depth_1(self) -> None:
        for query in MODERATE_QUERIES:
            assert route(query).retrieval_depth == 1, query

    def test_complex_maps_to_depth_2(self) -> None:
        for query in COMPLEX_QUERIES:
            assert route(query).retrieval_depth == 2, query

    def test_depth_map_matches_constant(self) -> None:
        for query in SIMPLE_QUERIES + MODERATE_QUERIES + COMPLEX_QUERIES:
            decision = route(query)
            assert decision.retrieval_depth == COMPLEXITY_TO_DEPTH[decision.complexity]

    def test_override_forces_depth_2_regardless_of_complexity(self) -> None:
        assert route("What is the capital?", retrieval_depth_override=2).retrieval_depth == 2

    def test_override_forces_depth_0_on_a_complex_query(self) -> None:
        query = COMPLEX_QUERIES[0]
        assert route(query).retrieval_depth == 2
        assert route(query, retrieval_depth_override=0).retrieval_depth == 0


class TestModuleActivation:
    def test_simple_activates_only_fact_lookup(self) -> None:
        for query in SIMPLE_QUERIES:
            assert route(query).activated_modules == ["fact_lookup"], query

    def test_activates_fact_lookup_for_simple_queries(self) -> None:
        assert "fact_lookup" in route("What is the capital?").activated_modules

    @pytest.mark.parametrize(
        "keyword",
        [
            "conflict",
            "conflicts",
            "contradict",
            "contradicts",
            "inconsistencies",
            "disagree",
            "outdated",
            "superseded",
            "versus",
            "vs",
        ],
    )
    def test_activates_contradiction_detection_on_conflict_keywords(self, keyword: str) -> None:
        """Activate contradiction detection for each supported conflict keyword."""
        # Regression guard: the hint pattern used to be \bconflict\b, which does
        # not match "conflicts", so the module never fired on the plural form.
        decision = route(f"Does the {keyword} in section 3 of these documents matter?")
        assert "contradiction_detection" in decision.activated_modules, keyword

    @pytest.mark.parametrize(
        "keyword", ["total", "totals", "average", "averages", "table", "tables", "80"]
    )
    def test_activates_numeric_reasoning_on_numeric_keywords(self, keyword: str) -> None:
        decision = route(f"What is the {keyword} for this service?")
        assert "numeric_reasoning" in decision.activated_modules, keyword

    def test_activates_multi_hop_on_comparison_keywords(self) -> None:
        assert "multi_hop" in route("Compare the two policies").activated_modules

    def test_complex_query_activates_at_least_two_modules(self) -> None:
        for query in COMPLEX_QUERIES:
            assert len(route(query).activated_modules) >= 2, query

    def test_every_activated_module_is_registered(self) -> None:
        for query in SIMPLE_QUERIES + MODERATE_QUERIES + COMPLEX_QUERIES:
            for name in route(query).activated_modules:
                assert name in AVAILABLE_MODULES

    def test_activation_has_no_duplicates(self) -> None:
        """Return each activated module at most once for complex queries."""
        for query in COMPLEX_QUERIES:
            names = route(query).activated_modules
            assert len(names) == len(set(names))

    def test_no_keywords_means_no_contradiction_or_numeric_modules(self) -> None:
        """Omit contradiction and numeric modules for a plain summary query."""
        modules = route("Summarize the document").activated_modules
        assert "contradiction_detection" not in modules
        assert "numeric_reasoning" not in modules


class TestNegationScoping:
    """Regression tests for the negation window (issue #82).

    Hint matching used to be positive-keyword-only, so "not a comparison"
    inflated the tier and fired multi_hop exactly like a real comparison. The
    negation window (NEGATION_WINDOW_WORDS tokens before the match) vetoes the
    intent; these tests pin the audit examples and the fix's boundaries.
    """

    def test_negated_comparison_stays_simple(self) -> None:
        """The audit example: an explicitly denied comparison must not inflate."""
        query = "This is not a comparison, just tell me the capital of France in one sentence."
        decision = route(query)
        assert decision.complexity == "simple"
        assert decision.activated_modules == ["fact_lookup"]

    def test_negated_conflict_does_not_activate_contradiction_detection(self) -> None:
        """A high-signal negated-conflict query keeps the contradiction module off.

        The query still lands 'complex' via its numeric/enumerate content, so
        the assertion exercises the negation veto in `route` itself, not the
        tier gate.
        """
        query = (
            "List every total mentioned and confirm there is no conflict between the two reports."
        )
        decision = route(query)
        assert decision.complexity == "complex"
        assert "contradiction_detection" not in decision.activated_modules

    def test_negated_conflict_preflight_query_is_not_flagged(self) -> None:
        query = "There is no conflict in this document."
        assert "contradiction_detection" not in route(query).activated_modules

    def test_between_bounded_gap_still_fires_multi_hop(self) -> None:
        """The tightened `between ... and` pattern keeps real distance queries."""
        decision = route("Compare between TCP and UDP.")
        assert "multi_hop" in decision.activated_modules

    def test_between_with_a_wide_gap_no_longer_fires_multi_hop(self) -> None:
        """`between` more than 3 words away from `and` no longer matches."""
        query = "What lies between the beginning of the document written and the end?"
        assert route(query).complexity in {"simple", "moderate"}
        assert complexity_score(query) < 0.5

    def test_negation_outside_the_window_does_not_veto(self) -> None:
        """A negation farther than the window back leaves the intent intact."""
        query = "Do not summarize. I want a real comparison of the two documents."
        tokens_before = query[: query.index("comparison")].split()
        assert "not" in tokens_before  # sanity: negation present, but earlier
        assert route(query).complexity in {"moderate", "complex"}

    def test_negated_numeric_hint_does_not_add_signal(self) -> None:
        """'no total' wording alone must not add the numeric signal."""
        without = complexity_score("Tell me about the strategy documents.")
        with_negated = complexity_score("Tell me about the strategy documents, with no total.")
        # The nominal sentence boundary keeps the negation inside the window,
        # so the added text only shifts the score via the length signal; assert
        # it does NOT jump the numeric signal (>= WEIGHT_NUMERIC sanity band).
        assert with_negated - without < 0.30

    def test_genuine_hints_unaffected_by_the_window(self) -> None:
        """Positive phrasing keeps firing: the window only vetoes negations."""
        assert route("Are there any conflicts in the document?").complexity == "moderate"
        assert (
            "contradiction_detection"
            in route("Are there any conflicts in the document?").activated_modules
        )
        assert "multi_hop" in route("Compare the two documents.").activated_modules

    def test_negated_compound_operations_do_not_inflate(self) -> None:
        """Negated operation words must not inflate compound-operation count."""
        query = "Do not compare and don't explain, just tell me the port."
        decision = route(query)
        assert decision.complexity == "simple"
        assert decision.activated_modules == ["fact_lookup"]

    def test_later_positive_match_fires_even_after_earlier_negation(self) -> None:
        """An earlier negated match must not shadow a genuine later match."""
        query = "Do not compare A; instead compare B and C in detail."
        decision = route(query)
        assert "multi_hop" in decision.activated_modules

    def test_decimals_and_abbreviations_do_not_break_negation_window(self) -> None:
        """Periods in 1.5%, v2.0, or e.g. must not terminate the negation scope."""
        assert route("There is no 1.5% difference.").complexity == "simple"
        assert "multi_hop" not in route("There is no v2.0 comparison.").activated_modules
        assert "contradiction_detection" not in route("No e.g. conflict exists.").activated_modules


class TestRoutingDecision:
    def test_to_dict_returns_exactly_the_contract_keys(self) -> None:
        """Serialize routing decisions with exactly the public contract keys."""
        assert set(route("What is the capital?").to_dict()) == {
            "complexity",
            "confidence",
            "retrieval_depth",
            "activated_modules",
        }

    def test_to_dict_does_not_alias_internal_list(self) -> None:
        decision = route("What is the capital?")
        payload = decision.to_dict()
        payload["activated_modules"].append("bogus")
        assert "bogus" not in decision.activated_modules

    def test_dataclass_fields(self) -> None:
        """Preserve explicitly supplied complexity and depth in a routing decision."""
        decision = RoutingDecision(
            complexity="simple",
            confidence=0.9,
            retrieval_depth=0,
            activated_modules=["fact_lookup"],
        )
        assert decision.complexity == "simple"
        assert decision.to_dict()["retrieval_depth"] == 0


class TestThresholds:
    @pytest.fixture
    def thresholds(self) -> tuple[float, float]:
        """Return the configured simple and complex score thresholds."""
        return settings.router_threshold_simple, settings.router_threshold_complex

    @staticmethod
    def _at(monkeypatch: pytest.MonkeyPatch, score: float) -> tuple[str, float]:
        """Classify a query with its complexity score fixed by monkeypatch."""
        monkeypatch.setattr("router.complexity_score", lambda _q: score)
        return classify("anything")

    def test_simple_moderate_boundary(self, monkeypatch, thresholds) -> None:
        """Classify scores just below and above the lower threshold."""
        lo, _ = thresholds
        assert self._at(monkeypatch, lo - 1e-6)[0] == "simple"
        assert self._at(monkeypatch, lo + 1e-6)[0] == "moderate"

    def test_moderate_complex_boundary(self, monkeypatch, thresholds) -> None:
        """Classify scores just below and above the upper threshold."""
        _, hi = thresholds
        assert self._at(monkeypatch, hi - 1e-6)[0] == "moderate"
        assert self._at(monkeypatch, hi + 1e-6)[0] == "complex"

    def test_score_exactly_at_thresholds(self, monkeypatch, thresholds) -> None:
        """Classify scores equal to either threshold as moderate."""
        # Boundary semantics: the simple threshold is exclusive (score == lo is
        # moderate) and the complex threshold is also exclusive (score == hi is
        # still moderate). Complex requires score strictly above hi.
        lo, hi = thresholds
        assert self._at(monkeypatch, lo)[0] == "moderate"
        assert self._at(monkeypatch, hi)[0] == "moderate"

    def test_moderate_confidence_peaks_between_thresholds(self, monkeypatch, thresholds) -> None:
        """Give the midpoint higher confidence than scores near either threshold."""
        lo, hi = thresholds
        step = (hi - lo) / 10
        _, near_lo = self._at(monkeypatch, lo + step)
        _, centre = self._at(monkeypatch, (lo + hi) / 2)
        _, near_hi = self._at(monkeypatch, hi - step)
        assert centre > near_lo
        assert centre > near_hi

    def test_complex_confidence_rises_away_from_upper_threshold(
        self, monkeypatch, thresholds
    ) -> None:
        """Increase complex confidence as the score rises above the threshold."""
        _, hi = thresholds
        room = 1.0 - hi
        _, near = self._at(monkeypatch, hi + room * 0.1)
        _, far = self._at(monkeypatch, hi + room * 0.5)
        assert far > near


class TestIdentifierScoping:
    def test_spec_identifiers_do_not_trigger_numeric_reasoning(self) -> None:
        """Standard/protocol numbers like RFC 793 must stay simple fact lookups."""
        for q in (
            "In what year was RFC 793 published?",
            "Which protocol does RFC 2616 specify?",
            "Which cipher suite does RFC 5246 identify?",
        ):
            decision = route(q)
            assert decision.complexity == "simple", q
            assert decision.activated_modules == ["fact_lookup"], q

    def test_reconcile_query_activates_multi_hop(self) -> None:
        decision = route(
            "Is TLS_RSA_WITH_AES_128_CBC_SHA mandatory or removed? "
            "Reconcile what RFC 5246 and RFC 8446 say."
        )
        assert decision.complexity in {"moderate", "complex"}
        assert "multi_hop" in decision.activated_modules
