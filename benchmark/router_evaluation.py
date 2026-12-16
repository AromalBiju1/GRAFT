"""Group-disjoint classification evaluation, separate from answer quality."""

import json
from collections import defaultdict
from collections.abc import Callable
from random import Random
from statistics import mean
from time import perf_counter
from typing import Any

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from router import COMPLEXITY_LABELS as ORDER
from router import classify_rules
from router.features import FEATURES, extract_features
from router.trained import parse_model
from scripts.train_router import ROOT, SEED, Row, datasets, fingerprint, fit, groups

Result = tuple[str, float, float]


def folds(rows: list[Row]):
    """Yield deterministic partitions with entire semantic families withheld."""
    split = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for a, b in split.split(rows, [r["complexity"] for r in rows], [r["group_id"] for r in rows]):
        train = [rows[i] for i in a]
        valid = [rows[i] for i in b]
        if groups(train) & groups(valid):
            raise ValueError("Validation leakage")
        yield train, valid


def predict(rows: list[Row], fn: Callable[[str], tuple[str, float]]) -> list[Result]:
    """Measure warm inference without model fitting or disk I/O."""
    fn(rows[0]["query"])
    results = []
    for r in rows:
        start = perf_counter()
        label, p = fn(r["query"])
        results.append((label, p, 1000 * (perf_counter() - start)))
    return results


def hypothesis(query: str, direction: str) -> str:
    """Feature-based error hypotheses, not causal diagnoses."""
    f = dict(zip(FEATURES, extract_features(query), strict=True))
    if direction == "over":
        if f["number"] and not f["arithmetic"]:
            return "Identifier or other literal number may inflate complexity"
        if f["words"] >= 14:
            return "Long context or multiple hints on a limited task"
        return "Reasoning vocabulary may describe evidence rather than a request"
    if f["tasks"] == 1:
        return "Implicit reasoning or dependency missed by task markers"
    return "Linear features may miss interactions between subtasks"


def metrics(rows: list[Row], results: list[Result], name: str) -> dict[str, Any]:
    """Summarize paired predictions, retaining every error for inspection."""
    actual = [r["complexity"] for r in rows]
    predicted = [x[0] for x in results]
    report = classification_report(
        actual, predicted, labels=list(ORDER), output_dict=True, zero_division=0
    )
    grouped: dict[str, list[str]] = defaultdict(list)
    correct: dict[str, list[int]] = defaultdict(list)
    errors = []
    for r, (label, p, _) in zip(rows, results, strict=True):
        gid = r["group_id"]
        grouped[gid].append(label)
        correct[gid].append(int(label == r["complexity"]))
        if label != r["complexity"]:
            direction = "under" if ORDER.index(label) < ORDER.index(r["complexity"]) else "over"
            errors.append(
                {
                    **r,
                    "predicted": label,
                    "confidence": p,
                    "classifier": name,
                    "direction": direction,
                    "hypothesis": hypothesis(r["query"], direction),
                }
            )
    consistency = [int(len(set(v)) == 1) for v in grouped.values() if len(v) > 1]
    return {
        "accuracy": 1 - len(errors) / len(rows),
        "macro_f1": report["macro avg"]["f1-score"],
        "classes": {c: report[c] for c in ORDER},
        "matrix": confusion_matrix(actual, predicted, labels=list(ORDER)).tolist(),
        "under": sum(e["direction"] == "under" for e in errors) / len(rows),
        "over": sum(e["direction"] == "over" for e in errors) / len(rows),
        "group_accuracy": mean(mean(v) for v in correct.values()),
        "consistency": mean(consistency) if consistency else None,
        "latency_ms": mean(x[2] for x in results),
        "errors": errors,
    }


def evaluate() -> dict[str, Any]:
    """Compare fixed candidates and learning curves before opening test predictions."""
    train, test = datasets()
    rows: list[Row] = []
    predictions: dict[str, list[Result]] = defaultdict(list)
    for part, valid in folds(train):
        if groups(test) & (groups(part) | groups(valid)):
            raise ValueError("Test leakage")
        rows.extend(valid)
        predictions["rules"].extend(predict(valid, classify_rules))
        ids = sorted(groups(part))
        Random(SEED).shuffle(ids)
        for name, subset in [
            ("small", [r for r in part if r["source"] != "synthetic"]),
            ("expanded", part),
            ("quarter", [r for r in part if r["group_id"] in ids[: len(ids) // 4]]),
            ("half", [r for r in part if r["group_id"] in ids[: len(ids) // 2]]),
        ]:
            predictions[name].extend(predict(valid, parse_model(fit(subset)[1]).predict))
    cv = {k: metrics(rows, v, k) for k, v in predictions.items()}
    choice = max(("expanded", "small"), key=lambda k: cv[k]["macro_f1"])
    report: dict[str, Any] = {"cv": cv, "selection": choice, "test_sha256": fingerprint(test)}
    domains = {r["domain"] for r in train}
    for name, fn in [
        ("rules", classify_rules),
        ("small", parse_model(fit([r for r in train if r["source"] != "synthetic"])[1]).predict),
        ("expanded", parse_model(fit(train)[1]).predict),
    ]:
        for split, subset in [
            ("test", test),
            ("seen", [r for r in test if r["domain"] in domains]),
            ("unseen", [r for r in test if r["domain"] not in domains]),
        ]:
            report.setdefault(split, {})[name] = metrics(subset, predict(subset, fn), name)
    return report


if __name__ == "__main__":
    report = evaluate()
    path = ROOT / ".graft/router-evaluation.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf8")
    for split in ("cv", "test", "seen", "unseen"):
        for name, m in report[split].items():
            print(
                split,
                name,
                *(
                    round(m[k], 4)
                    for k in (
                        "accuracy",
                        "macro_f1",
                        "under",
                        "over",
                        "latency_ms",
                        "group_accuracy",
                    )
                ),
                m["consistency"],
                m["matrix"],
            )
