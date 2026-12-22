"""Validated, dependency-free inference for exported multinomial models."""

import json
import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .features import FEATURE_VERSION, FEATURES, extract_features

DEFAULT_MODEL = Path(__file__).with_name("artifacts") / "complexity_v1.json"
LABELS = ("complex", "moderate", "simple")


def _vector(values: Any, size: int = len(FEATURES)) -> tuple[float, ...]:
    if (
        not isinstance(values, list)
        or len(values) != size
        or any(type(x) not in (float, int) or not -1e12 < x < 1e12 for x in values)
    ):
        raise ValueError("Invalid model parameter vector")
    return tuple(values)


@dataclass(frozen=True)
class Model:
    """Immutable coefficients in fixed class and feature order."""

    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[tuple[float, ...], ...]
    intercepts: tuple[float, ...]

    def probabilities(self, query: str) -> tuple[float, ...]:
        """Apply standardization and numerically stable softmax."""
        z = [
            (x - m) / s
            for x, m, s in zip(extract_features(query), self.means, self.scales, strict=True)
        ]
        scores = [
            b + sum(w * x for w, x in zip(row, z, strict=True))
            for row, b in zip(self.weights, self.intercepts, strict=True)
        ]
        exp = [math.exp(x - max(scores)) for x in scores]
        return tuple(x / sum(exp) for x in exp)

    def predict(self, query: str) -> tuple[str, float]:
        """Return winning class and uncalibrated probability."""
        p = self.probabilities(query)
        return LABELS[p.index(max(p))], round(max(p), 3)


def parse_model(data: Any) -> Model:
    """Reject incompatible versions, dimensions and unsafe numerical ranges."""
    if (
        not isinstance(data, dict)
        or type(data.get("format")) is not int
        or type(data.get("schema")) is not int
        or data.get("format") != 1
        or data.get("schema") != FEATURE_VERSION
        or data.get("features") != list(FEATURES)
        or data.get("labels") != list(LABELS)
    ):
        raise ValueError("Incompatible classifier schema")
    rows = data.get("weights")
    scales = _vector(data.get("scales"))
    if min(scales) < 1e-12 or not isinstance(rows, list) or len(rows) != len(LABELS):
        raise ValueError("Invalid scales or coefficient matrix")
    return Model(
        _vector(data.get("means")),
        scales,
        tuple(_vector(r) for r in rows),
        _vector(data.get("intercepts"), len(LABELS)),
    )


def load_model(path: Path) -> Model:
    """Strict loader for measurements and explicit artifact verification."""
    return parse_model(json.loads(path.read_text(encoding="utf8")))


@lru_cache(maxsize=4)
def optional_model(path: Path | None) -> Model | None:
    """Cache both successes and failures to avoid repeated disk reads."""
    try:
        return load_model(path or DEFAULT_MODEL)
    except (OSError, ValueError, RecursionError) as exc:
        logging.getLogger(__name__).warning(
            "Using router rules after model load failed at %s (%s)", path or DEFAULT_MODEL, exc
        )
        return None
