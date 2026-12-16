"""Paired benchmark with explicit classifier selection and shared ablations."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from benchmark import runner as b
from embeddings import active_provider, embed_text
from retrieval import retrieve
from router import RoutingDecision, classify_rules, make_decision
from router.trained import load_model
from scripts.train_router import COMPARISON, ROOT, comparison_rows, datasets, fingerprint


def compare(
    path: Path = COMPARISON, setup_name: str = "graft", repeats: int = 3, judge: bool = False
) -> dict[str, Any]:
    """Verify a benchmark-free artifact and measure alternating paired runs."""
    if repeats < 1:
        raise ValueError("At least one benchmark repeat required")
    model, load_ms = b.measure_latency(load_model, path)
    training = comparison_rows(datasets()[0])
    if json.loads(path.read_text())["training"]["sha256"] != fingerprint(training):
        raise ValueError("Use the isolated comparison model, excluding the benchmark bank")
    records = b.load_dataset(ROOT / "data/sample_docs/benchmark.jsonl")
    if {r.query for r in records} & {r["query"] for r in training}:
        raise ValueError("Benchmark leakage")
    setup = b.get_setup(setup_name)
    b.verify_benchmark_chunk_ids_exist(records)
    registry = b._module_registry()
    client = b._default_judge_client() if judge else None
    classifiers = {"rules": classify_rules, "trained": model.predict}
    rows: list[dict[str, Any]] = []
    timings: dict[str, float] = {}

    def timed(query: str, *, retrieval_depth_override: int | None = None) -> RoutingDecision:
        start = perf_counter()
        decision = make_decision(query, classifier(query), retrieval_depth_override)
        timings["router_ms"] = (perf_counter() - start) * 1000
        return decision

    b._seed_rngs(b.DEFAULT_SEED)
    for name in classifiers:
        classifier = classifiers[name]
        b.run_graft(
            "warmup", records[0].query, embed_text, retrieve, registry, setup, router_fn=timed
        )
    for rep in range(repeats):
        for i, record in enumerate(records):
            row: dict[str, Any] = {"query": record.query, "repeat": rep}
            order = list(classifiers)
            if (rep + i) % 2:
                order.reverse()
            for name in order:
                classifier = classifiers[name]
                out, ms = b.measure_latency(
                    b.run_graft,
                    f"router-{rep}-{i}",
                    record.query,
                    embed_text,
                    retrieve,
                    registry,
                    setup,
                    router_fn=timed,
                )
                score, skipped = b._judge_score_for_answer(
                    record.query, record.expected_answer, out["answer"], client
                )
                row[name] = {
                    **b._score(out["answer"], out["retrieval"], out["module_results"], record, ms),
                    **timings,
                    "routing": out["routing"],
                    "judge": None if skipped else score,
                }
            rows.append(row)
    summary = {}
    for name in classifiers:
        scores = [r[name]["judge"] for r in rows if r[name]["judge"] is not None]
        summary[name] = {
            **b.aggregate(rows, name),
            "router_ms": mean(r[name]["router_ms"] for r in rows),
            "judge": mean(scores) if scores else None,
        }
    return {
        "setup": setup.name,
        "provider": active_provider(),
        "load_ms": load_ms,
        "summary": summary,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=b.SETUP_NAMES, default="graft")
    parser.add_argument("--model", type=Path, default=COMPARISON)
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    result = compare(args.model, args.setup, judge=args.judge)
    print(result["summary"], result["provider"], result["load_ms"])
    (ROOT / f".graft/comparison-{args.setup}.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
