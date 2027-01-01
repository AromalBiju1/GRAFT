"""Contradiction detection — compares claims across retrieved sources.

Uses lazy NLI predictions with the original surface heuristic as an offline fallback.
Output matches docs/interfaces.md section 7.4 plus structured conflict list.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Protocol, TypedDict

from config import settings
from modules.base import BaseModule, ModuleResult

logger = logging.getLogger(__name__)
NLI_MODEL = "microsoft/deberta-v3-mnli"
NLI_CONTRADICTION_THRESHOLD = 0.7
NLI_DEFAULT_BATCH_SIZE = 16


class NLIPrediction(TypedDict):
    """Label and probability returned by an NLI client."""

    label: str
    score: float


class NLIClient(Protocol):
    """Predict the relationship between a premise and a hypothesis."""

    def predict(self, premise: str, hypothesis: str) -> NLIPrediction: ...


class NLIUnavailableError(RuntimeError):
    """The NLI backend cannot provide a usable prediction."""


def _normalize_label(label: str, id2label: dict[Any, str] | None = None) -> str:
    normalized = label.strip().lower()
    if normalized.startswith("label_") and id2label:
        index = normalized.removeprefix("label_")
        if index.isdigit():
            mapped = id2label.get(int(index), id2label.get(index, label))
            normalized = mapped.strip().lower()
    if normalized not in {"contradiction", "entailment", "neutral"}:
        # Class indices have no universal ordering; never guess their meaning.
        raise NLIUnavailableError(f"Unrecognized NLI label: {label!r}")
    return normalized


def _try_load_onnx_nli_pipeline(model_name: str, *, quantize_int8: bool = True) -> Any | None:
    """Optionally load an ONNX Runtime NLI pipeline (INT8 when supported)."""
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer, pipeline
    except Exception:
        return None

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = ORTModelForSequenceClassification.from_pretrained(model_name, export=True)
    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            src_model = Path(model.model_path)
            if src_model.is_file():
                out_dir = Path(mkdtemp(prefix="graft_nli_int8_"))
                dst_model = out_dir / "model_int8.onnx"
                quantize_dynamic(
                    model_input=str(src_model),
                    model_output=str(dst_model),
                    weight_type=QuantType.QInt8,
                )
                model = ORTModelForSequenceClassification.from_pretrained(
                    str(out_dir), file_name=dst_model.name
                )
        except Exception as exc:
            logger.warning("ONNX INT8 quantization skipped for %s: %s", model_name, exc)
    return pipeline("text-classification", model=model, tokenizer=tokenizer)


def _client_supports_batch(client: Any) -> bool:
    """Return True if *client* explicitly implements ``predict_batch``."""
    if callable(getattr(type(client), "predict_batch", None)):
        return True
    if type(client).__module__ == "unittest.mock":
        return False
    instance_dict = getattr(client, "__dict__", {})
    return "predict_batch" in instance_dict and callable(instance_dict["predict_batch"])


class TransformersNLIClient:
    """Load a text-classification pipeline on first prediction, once per client."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        use_onnx: bool | None = None,
        batch_size: int | None = None,
    ) -> None:
        self._model_name = model_name or NLI_MODEL
        self._use_onnx = use_onnx
        self._batch_size = batch_size
        self._pipeline: Any = None
        self._failure: str | None = None
        self._lock = threading.Lock()

    def _load_pipeline(self) -> Any:
        with self._lock:
            if self._failure is not None:
                raise NLIUnavailableError(self._failure)
            if self._pipeline is None:
                want_onnx = (
                    bool(getattr(settings, "nli_use_onnx", False))
                    if self._use_onnx is None
                    else bool(self._use_onnx)
                )
                try:
                    if want_onnx:
                        onnx_pipe = _try_load_onnx_nli_pipeline(self._model_name)
                        if onnx_pipe is not None:
                            self._pipeline = onnx_pipe
                            return self._pipeline
                    from transformers import pipeline

                    self._pipeline = pipeline("text-classification", model=self._model_name)
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    self._failure = f"Cannot initialize {self._model_name}: {exc}"
                    raise NLIUnavailableError(self._failure) from exc
            return self._pipeline

    def _id2label(self, classifier: Any) -> dict[Any, str] | None:
        model = getattr(classifier, "model", None)
        config = getattr(model, "config", None)
        return getattr(config, "id2label", None)

    def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Classify a single text pair, truncating to the model's input limit."""
        classifier = self._load_pipeline()
        try:
            output = classifier({"text": premise, "text_pair": hypothesis}, truncation=True)
        except (ImportError, OSError, RuntimeError) as exc:
            raise NLIUnavailableError(f"NLI inference unavailable: {exc}") from exc
        prediction = output[0] if isinstance(output, (list, tuple)) else output
        return {
            "label": _normalize_label(prediction["label"], self._id2label(classifier)),
            "score": float(prediction["score"]),
        }

    def predict_batch(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int | None = None,
    ) -> list[NLIPrediction]:
        """Classify all ``(premise, hypothesis)`` pairs in one batched pipeline call."""
        if not pairs:
            return []
        classifier = self._load_pipeline()
        resolved_batch_size = max(
            1,
            int(
                batch_size
                if batch_size is not None
                else (
                    self._batch_size
                    if self._batch_size is not None
                    else getattr(settings, "nli_batch_size", NLI_DEFAULT_BATCH_SIZE)
                )
            ),
        )
        payload = [{"text": premise, "text_pair": hypothesis} for premise, hypothesis in pairs]
        try:
            output = classifier(payload, batch_size=resolved_batch_size, truncation=True)
        except (ImportError, OSError, RuntimeError) as exc:
            raise NLIUnavailableError(f"NLI inference unavailable: {exc}") from exc
        raw_items = list(output) if isinstance(output, (list, tuple)) else [output]
        if len(raw_items) != len(pairs):
            raise NLIUnavailableError(
                f"Expected {len(pairs)} NLI predictions, got {len(raw_items)}"
            )
        id2label = self._id2label(classifier)
        return [
            {
                "label": _normalize_label(item["label"], id2label),
                "score": float(item["score"]),
            }
            for item in raw_items
        ]

    def warmup(self) -> bool:
        """Eagerly load the NLI pipeline and run a tiny probe."""
        try:
            _ = self.predict_batch([("warm up premise", "warm up hypothesis")], batch_size=1)
            return True
        except (NLIUnavailableError, ImportError, OSError, RuntimeError) as exc:
            logger.warning("NLI warmup failed: %s", exc)
            return False


_default_nli_client = TransformersNLIClient(
    model_name=str(getattr(settings, "nli_model", NLI_MODEL) or NLI_MODEL)
)


def warmup_nli() -> bool:
    """Warm up the default process-wide NLI client (for optional startup warmup)."""
    warmup_fn = getattr(_default_nli_client, "warmup", None)
    if callable(warmup_fn):
        return bool(warmup_fn())
    return False


_NEGATION_RE = re.compile(
    r"\b(no[nt]?|never|not|without|banned|prohibited|deprecated|obsolete|must not|cannot)\b", re.I
)


def _has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(text))


def _keyword_overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


class ContradictionDetectionModule(BaseModule):
    """Compare overlapping passages with NLI or the original heuristic fallback."""

    name = "contradiction_detection"

    def __init__(self, nli_client: NLIClient | None = None) -> None:
        self.nli_client = nli_client if nli_client is not None else _default_nli_client

    def run(self, request_id: str, query: str, context: list[dict[str, Any]]) -> ModuleResult:
        if len(context) < 2:
            return ModuleResult(
                request_id=request_id,
                module=self.name,
                result={
                    "conflicts": [],
                    "summary": "Need at least 2 passages to detect contradictions.",
                },
                evidence=list(context),
                confidence=0.3,
                metadata={"reason": "insufficient_context"},
            )

        conflicts: list[dict[str, Any]] = []
        nli_pairs = 0
        fallback_pairs = 0
        nli_batch_calls = 0

        # Collect all candidate pairs first so NLI runs in a single batched call.
        candidates: list[tuple[int, int, str, str, float]] = []
        for i in range(len(context)):
            for j in range(i + 1, len(context)):
                a = str(context[i].get("text", ""))
                b = str(context[j].get("text", ""))
                overlap = _keyword_overlap(a, b)
                if overlap >= 0.25:
                    candidates.append((i, j, a, b, overlap))

        def _append_heuristic(i: int, j: int, a: str, b: str, overlap: float) -> None:
            neg_a, neg_b = _has_negation(a), _has_negation(b)
            if neg_a != neg_b:
                conflicts.append(
                    {
                        "passage_a": {"chunk_id": context[i].get("chunk_id"), "text": a[:400]},
                        "passage_b": {"chunk_id": context[j].get("chunk_id"), "text": b[:400]},
                        "overlap": round(overlap, 3),
                        "signal": "negation_mismatch",
                        "message": (
                            "Potential contradiction: similar topic but opposite "
                            "polarity (stub heuristic)."
                        ),
                    }
                )

        def _record_prediction(
            i: int, j: int, a: str, b: str, overlap: float, prediction: NLIPrediction
        ) -> None:
            nonlocal nli_pairs
            label = _normalize_label(prediction["label"])
            score = float(prediction["score"])
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise NLIUnavailableError(f"Invalid NLI score: {score!r}")
            nli_pairs += 1
            if label == "contradiction" and score > NLI_CONTRADICTION_THRESHOLD:
                conflicts.append(
                    {
                        "passage_a": {"chunk_id": context[i].get("chunk_id"), "text": a[:400]},
                        "passage_b": {"chunk_id": context[j].get("chunk_id"), "text": b[:400]},
                        "overlap": round(overlap, 3),
                        "signal": "nli_contradiction",
                        "message": "Potential contradiction detected by NLI.",
                        "nli_label": label,
                        "nli_score": score,
                    }
                )

        if candidates:
            if not getattr(settings, "enable_nli", True):
                for i, j, a, b, overlap in candidates:
                    fallback_pairs += 1
                    _append_heuristic(i, j, a, b, overlap)
            elif _client_supports_batch(self.nli_client):
                pair_inputs = [(a, b) for _, _, a, b, _ in candidates]
                batch_predictions: list[NLIPrediction] | None = None
                try:
                    batch_predictions = list(self.nli_client.predict_batch(pair_inputs))  # type: ignore[attr-defined]
                    if len(batch_predictions) != len(candidates):
                        raise NLIUnavailableError(
                            f"Expected {len(candidates)} NLI predictions, "
                            f"got {len(batch_predictions)}"
                        )
                    nli_batch_calls = 1
                except (NLIUnavailableError, ImportError, OSError) as exc:
                    logger.warning("Using contradiction heuristic: %s", exc)
                    batch_predictions = None

                if batch_predictions is None:
                    for i, j, a, b, overlap in candidates:
                        fallback_pairs += 1
                        _append_heuristic(i, j, a, b, overlap)
                else:
                    for (i, j, a, b, overlap), pred in zip(
                        candidates, batch_predictions, strict=True
                    ):
                        try:
                            _record_prediction(i, j, a, b, overlap, pred)
                        except (NLIUnavailableError, ImportError, OSError) as exc:
                            logger.warning("Using contradiction heuristic: %s", exc)
                            fallback_pairs += 1
                            _append_heuristic(i, j, a, b, overlap)
            else:
                for i, j, a, b, overlap in candidates:
                    try:
                        prediction = self.nli_client.predict(a, b)
                        _record_prediction(i, j, a, b, overlap, prediction)
                    except (NLIUnavailableError, ImportError, OSError) as exc:
                        logger.warning("Using contradiction heuristic: %s", exc)
                        fallback_pairs += 1
                        _append_heuristic(i, j, a, b, overlap)

        summary = (
            f"Flagged {len(conflicts)} potential conflict(s) (heuristic, needs NLI verification)."
            if conflicts
            else "No contradictions flagged by stub heuristic."
        )
        if nli_pairs:
            method = "NLI with heuristic fallback" if fallback_pairs else "NLI"
            summary = (
                f"Flagged {len(conflicts)} potential conflict(s) ({method})."
                if conflicts
                else f"No contradictions flagged by {method}."
            )
        confidence = 0.75 if conflicts else 0.55
        return ModuleResult(
            request_id=request_id,
            module=self.name,
            result={"conflicts": conflicts, "summary": summary},  # type: ignore[arg-type]
            evidence=list(context),
            confidence=confidence,
            metadata={
                "conflicts_found": len(conflicts),
                **(
                    {"heuristic": "negation_mismatch + keyword_overlap"}
                    if not nli_pairs or fallback_pairs
                    else {}
                ),
                "nli_pairs": nli_pairs,
                "fallback_pairs": fallback_pairs,
                "nli_batch_calls": nli_batch_calls,
            },
        )


__all__ = [
    "ContradictionDetectionModule",
    "NLIClient",
    "NLIPrediction",
    "NLIUnavailableError",
    "TransformersNLIClient",
    "warmup_nli",
]
