"""Train and export the optional router offline."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from router.features import FEATURE_VERSION, FEATURES, extract_features
from router.trained import DEFAULT_MODEL, LABELS, parse_model

Row = dict[str, str]
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/router"
SEED = 42
COMPARISON = ROOT / ".graft/router-comparison.json"


def groups(rows: list[Row]) -> set[str]:
    """Semantic units used for all splits."""
    return {r["group_id"] for r in rows}


def validate(rows: list[Row]) -> None:
    """Check complete annotations, unique text, group coherence and balance."""
    seen: set[str] = set()
    by_group: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        if not isinstance(r, dict) or any(
            not isinstance(r.get(k), str) or not r[k].strip()
            for k in (
                "query",
                "group_id",
                "domain",
                "annotation",
                "source",
                "variant",
                "complexity",
            )
        ):
            raise ValueError("Missing annotation")
        key = " ".join(r["query"].casefold().split()).rstrip("?.!")
        if (
            key in seen
            or r["complexity"] not in LABELS
            or r["variant"] not in ("original", "paraphrase")
        ):
            raise ValueError(f"Duplicate or invalid annotation: {key}")
        seen.add(key)
        by_group[r["group_id"]].append(r)
    counts: Counter[str] = Counter()
    for gid, items in by_group.items():
        if (
            len({(r["complexity"], r["domain"]) for r in items}) != 1
            or sum(r["variant"] == "original" for r in items) != 1
        ):
            raise ValueError(f"Inconsistent group {gid}")
        counts[items[0]["complexity"]] += 1
    if set(counts) != set(LABELS) or max(counts.values()) > 2 * min(counts.values()):
        raise ValueError("Missing or imbalanced classes")


def datasets() -> tuple[list[Row], list[Row]]:
    """Check both frozen files including cross-split duplicates."""
    train, test = (
        [
            json.loads(line)
            for line in (DATA / f"{name}.jsonl").read_text(encoding="utf8").splitlines()
        ]
        for name in ("train", "test")
    )
    if groups(train) & groups(test):
        raise ValueError("Group leakage")
    for rows in (train, test, train + test):
        validate(rows)
    return train, test


def comparison_rows(train: list[Row]) -> list[Row]:
    """Exclude entire benchmark and seed families, including synthetic rewrites."""
    bank = groups([r for r in train if r["source"] != "synthetic"])
    return [r for r in train if r["group_id"] not in bank]


def fingerprint(rows: list[Row]) -> str:
    """Hash canonical records independently of platform line endings."""
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def fit(rows: list[Row]) -> tuple[Any, dict[str, Any]]:
    """Fit all preprocessing within this partition and return portable parameters."""
    x = [extract_features(r["query"]) for r in rows]
    y = [r["complexity"] for r in rows]
    pipeline = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, random_state=SEED, max_iter=1000)
    )
    pipeline.fit(x, y)
    scaler, lr = pipeline.steps[0][1], pipeline.steps[1][1]
    artifact = {
        "format": 1,
        "schema": FEATURE_VERSION,
        "features": list(FEATURES),
        "labels": lr.classes_.tolist(),
        "means": scaler.mean_.tolist(),
        "scales": scaler.scale_.tolist(),
        "weights": lr.coef_.tolist(),
        "intercepts": lr.intercept_.tolist(),
        "training": {
            "seed": SEED,
            "sklearn": sklearn.__version__,
            "C": lr.C,
            "groups": len(groups(rows)),
            "counts": dict(Counter(y)),
            "sha256": fingerprint(rows),
        },
    }
    parse_model(artifact)
    return pipeline, artifact


def main() -> None:
    """Validate or export the deployment and isolated comparison models."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    train, test = datasets()
    for data in (train, test):
        print(
            len(data),
            len(groups(data)),
            Counter(r["complexity"] for r in data),
            Counter(r["domain"] for r in data),
        )
    if args.validate:
        return
    for path, rows in [
        (DEFAULT_MODEL, train),
        (COMPARISON, comparison_rows(train)),
    ]:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(fit(rows)[1], indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
