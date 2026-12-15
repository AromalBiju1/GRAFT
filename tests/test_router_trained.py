"""Feature, portability, leakage and routing contract tests for issue 63."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmark.router_comparison import compare
from benchmark.router_evaluation import folds, metrics
from config import settings
from router import classify, classify_rules, make_decision, route
from router.features import FEATURES, extract_features
from router.trained import DEFAULT_MODEL, LABELS, load_model, optional_model, parse_model
from scripts.train_router import datasets, fingerprint, fit, groups, validate


def signals(query):
    return dict(zip(FEATURES, extract_features(query), strict=True))


def test_order_and_requests():
    q = "Calculate rent and calculate fees."
    f = signals(q)
    assert f["characters"] == len(q) and f["words"] == 5
    assert f["tasks"] == f["clauses"] == 2
    assert f["operations"] == 1
    assert signals("Compare A and B; explain why")["operations"] == 2
    assert signals("Compare A and B")["tasks"] == 1
    assert signals("What changed? Who approved it?")["tasks"] == 2
    assert tuple(f.values()) == extract_features(q)
    assert list(FEATURES) == json.loads(DEFAULT_MODEL.read_text())["features"]


def test_intents():
    assert signals("RFC 793")["number"] == 1
    assert not signals("RFC 793")["arithmetic"]
    assert signals("Compute average sales")["arithmetic"]
    assert signals("Compare both rates")["multi_hop"]
    assert signals("Reconcile the accounts")["contradiction"]
    assert not signals("Do not compare revisions")["comparison"]
    assert not signals("Do not calculate 2.5 percent")["arithmetic"]
    assert signals("Do not compare A; compare B instead")["comparison"]


@pytest.mark.parametrize("bad", [None, 123, "", "  "])
def test_input(bad, monkeypatch):
    monkeypatch.setattr(settings, "router_use_trained", True)
    for fn in (extract_features, route):
        with pytest.raises(ValueError):
            fn(bad)


def test_default_and_cache(monkeypatch):
    optional_model.cache_clear()
    monkeypatch.setattr(settings, "router_use_trained", False)
    q = "What does RFC 793 define?"
    assert classify(q) == classify_rules(q)
    assert optional_model.cache_info().misses == 0
    monkeypatch.setattr(settings, "router_use_trained", True)
    monkeypatch.setattr(settings, "router_model_path", DEFAULT_MODEL)
    assert classify(q) == load_model(DEFAULT_MODEL).predict(q)
    assert route(q, retrieval_depth_override=2).retrieval_depth == 2
    assert optional_model.cache_info().hits == 1


@pytest.mark.parametrize("content", [None, "{", "[]", '{"format": 100}'])
def test_fallback_and_strict_benchmark(content, tmp_path, monkeypatch, caplog):
    path = tmp_path / "bad.json"
    if content is not None:
        path.write_text(content)
    monkeypatch.setattr(settings, "router_model_path", path)
    monkeypatch.setattr(settings, "router_use_trained", True)
    assert classify("Why?") == classify_rules("Why?")
    assert "Using router rules" in caplog.text
    with pytest.raises((ValueError, OSError)):
        compare(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schema", 2),
        ("features", []),
        ("labels", []),
        ("weights", [[0]] * 3),
        ("means", [float("nan")] * len(FEATURES)),
        ("scales", [0] * len(FEATURES)),
        ("intercepts", [True] * 3),
    ],
)
def test_corruption(key, value):
    with pytest.raises(ValueError):
        parse_model({**json.loads(DEFAULT_MODEL.read_text()), key: value})


def test_no_training_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys,router; router.settings.router_use_trained=True; "
            "router.route('Why?'); assert 'sklearn' not in sys.modules",
        ],
        check=True,
    )


def test_gating():
    q = "Compare both totals and explain conflicts."
    assert make_decision(q, ("simple", 0.4)).activated_modules == ["fact_lookup"]
    decision = make_decision(q, ("moderate", 0.6))
    assert decision.to_dict() == {
        "complexity": "moderate",
        "confidence": 0.6,
        "retrieval_depth": 1,
        "activated_modules": [
            "fact_lookup",
            "contradiction_detection",
            "numeric_reasoning",
            "multi_hop",
        ],
    }
    assert make_decision("Hello", ("complex", 0.8)).activated_modules == [
        "fact_lookup",
        "multi_hop",
    ]


def test_partitions():
    train, test = datasets()
    assert not groups(train) & groups(test)
    held = []
    for part, valid in folds(train):
        assert not groups(part) & groups(valid)
        held.extend(valid)
    assert sorted(r["query"] for r in held) == sorted(r["query"] for r in train)
    with pytest.raises(ValueError, match="isolated"):
        compare(DEFAULT_MODEL)


def test_invalid_data():
    train, _ = datasets()
    for row in (
        train[0],
        {},
        dict(train[0], query="Other?", variant="paraphrase", complexity="complex"),
        dict(train[0], complexity="invalid"),
    ):
        with pytest.raises(ValueError):
            validate([*train, row])
    with pytest.raises(ValueError, match="imbalanced"):
        validate([r for r in train if r["complexity"] != "simple"])


def test_reproducible_and_portable(tmp_path: Path):
    train, test = datasets()
    pipeline, artifact = fit(train)
    assert artifact == fit(train)[1]
    path = tmp_path / "model.json"
    path.write_text(json.dumps(artifact))
    model = load_model(path)
    assert json.loads(DEFAULT_MODEL.read_text())["training"]["sha256"] == fingerprint(train)
    queries = [r["query"] for r in train + test]
    x = [extract_features(q) for q in queries]
    for q, probs, label in zip(
        queries, pipeline.predict_proba(x), pipeline.predict(x), strict=True
    ):
        actual = model.probabilities(q)
        assert actual == pytest.approx(probs, abs=1e-12)
        assert sum(actual) == pytest.approx(1)
        assert model.predict(q) == (label, round(max(actual), 3))
        assert label in LABELS


def test_errors():
    rows = [
        {"query": "What?", "group_id": str(i), "complexity": c}
        for i, c in enumerate(("simple", "moderate", "complex"))
    ]
    result = metrics(rows, [("simple", 0.8, 1), ("complex", 0.6, 1), ("simple", 0.7, 1)], "trial")
    assert result["accuracy"] == pytest.approx(1 / 3)
    assert result["matrix"] == [[1, 0, 0], [0, 0, 1], [1, 0, 0]]
    assert result["over"] == result["under"] == 1 / 3
    assert result["errors"][1]["group_id"] == "2"
    assert result["errors"][1]["classifier"] == "trial"


def test_comparison_uses_explicit_classifiers_and_ablation(tmp_path, monkeypatch):
    from benchmark import router_comparison as paired
    from scripts.train_router import comparison_rows

    train, _ = datasets()
    bank = next(r for r in train if r["source"] == "benchmark")
    subset = comparison_rows([*train, dict(bank, source="synthetic")])
    assert bank["group_id"] not in groups(subset)
    path = tmp_path / "isolated.json"
    path.write_text(json.dumps(fit(subset)[1]))
    b = paired.b
    record = b.BenchmarkRecord(1, "Resolve conflicting claims.", ("leaf",), "hello")
    monkeypatch.setattr(b, "load_dataset", lambda _: [record])
    verified: list[list] = []
    monkeypatch.setattr(b, "verify_benchmark_chunk_ids_exist", verified.append)
    monkeypatch.setattr(paired, "embed_text", lambda _: [1.0])
    monkeypatch.setattr(paired, "active_provider", lambda: "fixture")
    monkeypatch.setattr(paired, "retrieve", lambda *a, **kw: [])
    monkeypatch.setattr(b, "synthesize", lambda *a: {"answer": "hello"})
    monkeypatch.setattr(settings, "router_use_trained", True)
    result = compare(path, "depth_always_0", 1)
    assert verified == [[record]]
    for key, fn in [("rules", classify_rules), ("trained", load_model(path).predict)]:
        row = result["rows"][0][key]
        assert row["routing"] == make_decision(record.query, fn(record.query), 0).to_dict()
        assert row["router_ms"] >= 0
        assert result["summary"][key]["accuracy_f1"] == 1
    assert result["rows"][0]["rules"]["routing"] != result["rows"][0]["trained"]["routing"]
