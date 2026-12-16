"""Shared negation-aware query signals and ordered classifier features."""

import re

#: How many tokens before a hint match a negation word may sit and still veto
#: the intent. 4 covers "not a real", "no actual" style connective padding.
NEGATION_WINDOW_WORDS = 4

#: Words that invert or cancel the claim being made about the hint.
_WORD_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|except|isn'?t|aren'?t|wasn'?t|don'?t|doesn'?t"
    r"|didn'?t|can'?t|cannot|won'?t|neither|nor)\b",
    re.I,
)

#: Any word-like token (keeps contractions whole for the window scan).
_WORD_TOKEN_RE = re.compile(r"[\w']+")


_CLAUSE_BOUNDARY_RE = re.compile(
    r"[;!?]|(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\betc)(?<!\bfig)\.\s+",
    re.I,
)


def _is_negated(match: re.Match[str], query: str) -> bool:
    """True when a negation word sits within the window before *match*.

    Looks at the last :data:`NEGATION_WINDOW_WORDS` word tokens preceding the
    match position within the same sentence/clause (splitting on ``;!?`` or
    sentence-ending ``. ``, never on decimal points like ``1.5`` or ``v2.0``).
    A negation in an earlier clause or outside that window has no veto:
    "Do not compare A; instead compare B and C" is a genuine comparison request.
    """
    prefix = query[: match.start()]
    parts = _CLAUSE_BOUNDARY_RE.split(prefix)
    clause_prefix = parts[-1] if parts else prefix
    window = _WORD_TOKEN_RE.findall(clause_prefix)[-NEGATION_WINDOW_WORDS:]
    return bool(_WORD_NEGATION_RE.search(" ".join(window)))


def _hint_fires(pattern: re.Pattern[str], query: str) -> bool:
    """Whether *pattern* matches *query* with at least one non-negated hit."""
    return any(not _is_negated(match, query) for match in pattern.finditer(query))


# Intent hints. These use word *stems* followed by ``\w*`` rather than
# ``\b<word>\b``: a bare ``\bconflict\b`` does not match "conflicts", which
# silently prevented contradiction detection from ever activating on the most
# natural phrasing. Stems keep singular, plural and inflected forms matched.
#
# Matching is negation-aware: a hint hit whose match is preceded within
# :data:`NEGATION_WINDOW_WORDS` tokens of a negation word does not count as
# intent (see :func:`_is_negated`), so "this is not a comparison" stops
# inflating the tier the same way a real comparison does.
_NUMERIC_HINTS = re.compile(
    r"(\$?\d[\d,]*(?:\.\d+)?[%$€₹]?|\btables?\b|\bcolumns?\b|\bsums?\b|\baverages?\b|\btotals?\b)",
    re.I,
)
_MULTI_HOP_HINTS = re.compile(
    r"(\bcompar\w+|\bcontrast\w+|\bdifferences?\b|\brelationships?\b"
    r"|\bacross\b|\bbetween\s+\S+(?:\s+\S+){0,3}\s+and\b|\bboth\b|\ball three\b|\bmultiple\b)",
    re.I,
)
_CONTRADICTION_HINTS = re.compile(
    r"(\bconflict\w*|\bcontradict\w*|\binconsist\w*|\bdisagree\w*|\bversus\b|\bvs\.?|"
    r"\boutdat\w*|\bsupersed\w*|\bobsolet\w*)",
    re.I,
)

# Clause boundaries: a query built from several of these is asking for several
# things at once, which is what separates "moderate" from "complex". A trailing
# "?" is deliberately excluded -- it terminates the query rather than adding a
# request, and counting it made every single-question lookup look compound.
_CLAUSE_MARKERS = (";", ",", " and ", " then ", " also ", " plus ", " as well as ")

# Distinct reasoning operations. A query requesting two or more of these is
# compound, e.g. "compare A and B and explain the differences" asks for a
# comparison *and* an explanation. The patterns are deliberately disjoint: a
# word like "difference" belongs to exactly one operation, otherwise the
# operation count double-counts and short comparisons get over-rated.
_OPERATION_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("compare", re.compile(r"\b(compare|contrast|differences?|versus|vs\.?|relationship)\b", re.I)),
    (
        "explain",
        re.compile(
            r"\b(explain|why|reason|describe|discuss|elaborate|summarize|summarise)\b", re.I
        ),
    ),
    ("enumerate", re.compile(r"\b(list|all|each|enumerate|every|across|per)\b", re.I)),
    (
        "aggregate",
        re.compile(
            r"\b(sum|total|average|mean|median|maximum|minimum|calculate|compute|count)\b", re.I
        ),
    ),
    (
        "detect_conflict",
        re.compile(
            r"(\bconflict\w*|\bcontradict\w*|\binconsist\w*|\bdisagree\w*|\bmismatch\w*"
            r"|\boutdat\w*|\bsupersed\w*|\bobsolet\w*)\b",
            re.I,
        ),
    ),
)


def _COMPOUND_OPERATION_COUNT(query: str) -> int:
    """Number of distinct non-negated reasoning operations the query asks for."""
    return sum(1 for _, pattern in _OPERATION_HINTS if _hint_fires(pattern, query))


FEATURE_VERSION = 1
FEATURES = (
    "characters",
    "words",
    "clauses",
    "tasks",
    "operations",
    "number",
    "arithmetic",
    "comparison",
    "multi_hop",
    "contradiction",
    "dependency",
    "lookup",
    "synthesis",
    "multiple_sources",
)
_ARITHMETIC = re.compile(
    r"\b(?:calculat\w*|comput\w*|sum|add|averag\w*|total|mean|median|ratio|percentage|"
    r"fraction|proportion|estimate|derive|convert|how (?:far|many|much|long)|combined|per|"
    r"remaining|gap|margin)\b",
    re.I,
)
_COMPARE = re.compile(
    r"\b(?:compar\w*|contrast\w*|differ\w*|versus|vs|higher|lower|more|less|fewer|cheaper|"
    r"faster|larger|smaller|shorter|longer|change\w*|distinguish|overlap|exceed\w*)\b",
    re.I,
)
_CONFLICT = re.compile(
    r"\b(?:reconcil\w*|resolv\w*|discrepanc\w*|diverg\w*|mismatch\w*|incompatible|"
    r"oppos\w*|despite|disputed|reversal|competing|but|whereas)\b",
    re.I,
)
_DEPEND = re.compile(
    r"\b(?:then|after|adjust\w*|correct\w*|accounting|reconstruct\w*|rebuild|trace|"
    r"normaliz\w*|rank\w*|under both|each|across|audit|prioritiz\w*)\b",
    re.I,
)
_LOOKUP = re.compile(
    r"\b(?:quote|read|stated|listed|printed|marked|name|define|definition|give|identify|"
    r"where|when|who|what is|according to|specified|reported)\b",
    re.I,
)
_SYNTHESIS = re.compile(
    r"\b(?:infer|explain|summari[sz]e|why|would|which|how|relate|connect|estimate|assess|"
    r"affect|determine|choose|justify|recommend|apply|evaluate|synthesi[sz]e)\b",
    re.I,
)
_SOURCES = re.compile(
    r"\b(?:both|two|all|across|between|each|multiple|three|reports|papers|records|logs|"
    r"filings|sources)\b",
    re.I,
)
_TASK = re.compile(
    r"\b(?:what|when|where|who|which|why|how|give|find|list|name|identify|calculate|"
    r"compute|compare|estimate|explain|rank|assess|check|determine|show|derive|"
    r"summari[sz]e|contrast|describe|state|choose|recommend|trace|reconcile|resolve|quote|"
    r"justify|evaluate|select|flag|infer|locate|report|add|subtract|verify|count|measure|"
    r"repeat|print|return|sort|provide)\b",
    re.I,
)
_JOIN = re.compile(r"\b(?:and(?: then)?|then|also|plus|as well as)\b|,(?!\d)", re.I)


def validate_query(query: str) -> None:
    """Apply the public router input contract."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")


def extract_features(query: str) -> tuple[int, ...]:
    """Count requests separately from the distinct legacy operation categories."""
    validate_query(query)
    q = query.strip()
    clauses = tasks = 0
    for sentence in _CLAUSE_BOUNDARY_RE.split(q):
        if not sentence.strip():
            continue
        clauses += 1
        requests = 0
        for match in _JOIN.finditer(sentence):
            tail = sentence[match.end() :].lstrip()
            if _TASK.match(tail):
                requests += 1
        clauses += requests
        tasks += requests + int(
            not _WORD_NEGATION_RE.match(sentence.strip().lower().removeprefix("do "))
        )
    return (
        len(q),
        len(q.split()),
        max(1, clauses),
        max(1, tasks),
        _COMPOUND_OPERATION_COUNT(q),
        int(bool(re.search(r"\d", q))),
        int(_hint_fires(_ARITHMETIC, q)),
        int(_hint_fires(_COMPARE, q)),
        int(_hint_fires(_MULTI_HOP_HINTS, q)),
        int(_hint_fires(_CONTRADICTION_HINTS, q) or _hint_fires(_CONFLICT, q)),
        int(_hint_fires(_DEPEND, q)),
        int(_hint_fires(_LOOKUP, q)),
        int(_hint_fires(_SYNTHESIS, q)),
        int(_hint_fires(_SOURCES, q)),
    )
