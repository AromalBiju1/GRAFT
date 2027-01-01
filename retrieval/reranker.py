"""Cascade-gated cross-encoder reranker with optional ONNX Runtime INT8 backend."""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from config import settings

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_MAX_LENGTH = 256
DEFAULT_RERANKER_TOP_N_MODERATE = 10
DEFAULT_RERANKER_TOP_N_COMPLEX = 16
DEFAULT_RERANKER_CASCADE_MARGIN = 0.08
_PASSAGE_MAX_CHARS = 960
_HALF_SLICE_CHARS = 470
_WHITESPACE_RE = re.compile(r"\s+")


def _compact_passage(raw_text: str) -> str:
    """Trim passage whitespace and preserve head + tail when exceeding character budget."""
    cleaned = _WHITESPACE_RE.sub(" ", raw_text).strip()
    if len(cleaned) <= _PASSAGE_MAX_CHARS:
        return cleaned
    return f"{cleaned[:_HALF_SLICE_CHARS]} ... {cleaned[-_HALF_SLICE_CHARS:]}"


_RERANKER_LOCK = threading.Lock()
_RERANKER_SINGLETON: CrossEncoderReranker | None = None
_RERANKER_FAILURE: str | None = None


def _select_device() -> str:
    explicit = os.environ.get("RERANKER_DEVICE", "").strip().lower()
    if explicit:
        return explicit
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _try_load_onnx_reranker(
    model_name: str,
    *,
    max_length: int,
    quantize_int8: bool,
) -> tuple[Any, Any, int] | None:
    """Load an ONNX Runtime sequence-classification reranker, optionally INT8 quantized."""
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer
    except Exception:
        return None

    local_only = bool(os.environ.get("HF_HUB_OFFLINE"))
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
    model = ORTModelForSequenceClassification.from_pretrained(
        model_name,
        export=True,
        local_files_only=local_only,
    )
    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            src_model = Path(model.model_path)
            if src_model.is_file():
                out_dir = Path(mkdtemp(prefix="graft_reranker_int8_"))
                dst_model = out_dir / "model_int8.onnx"
                quantize_dynamic(
                    model_input=str(src_model),
                    model_output=str(dst_model),
                    weight_type=QuantType.QInt8,
                )
                model = ORTModelForSequenceClassification.from_pretrained(
                    str(out_dir),
                    file_name=dst_model.name,
                )
        except Exception as exc:
            logger.warning("ONNX INT8 quantization skipped for %s: %s", model_name, exc)
    return tokenizer, model, max_length


class CrossEncoderReranker:
    """Cross-encoder wrapper supporting ONNX Runtime INT8 with PyTorch fallback."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        max_length: int = DEFAULT_RERANKER_MAX_LENGTH,
        device: str | None = None,
        use_onnx: bool | None = None,
        quantize_int8: bool = True,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = device or _select_device()
        self.backend = "pytorch"
        self._model: Any = None
        self._onnx_tokenizer: Any = None
        self._onnx_model: Any = None

        want_onnx = (
            bool(getattr(settings, "reranker_use_onnx", False))
            if use_onnx is None
            else bool(use_onnx)
        )
        if want_onnx and self.device == "cpu":
            loaded = _try_load_onnx_reranker(
                model_name, max_length=max_length, quantize_int8=quantize_int8
            )
            if loaded is not None:
                self._onnx_tokenizer, self._onnx_model, _ = loaded
                self.backend = "onnx_int8" if quantize_int8 else "onnx"
                return

        from sentence_transformers import CrossEncoder

        try:
            self._model = CrossEncoder(
                model_name,
                device=self.device,
                max_length=max_length,
                local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")),
            )
        except TypeError:
            self._model = CrossEncoder(
                model_name,
                device=self.device,
                max_length=max_length,
            )

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        if self._onnx_model is not None and self._onnx_tokenizer is not None:
            queries = [q for q, _ in pairs]
            passages = [p for _, p in pairs]
            encoded = self._onnx_tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            outputs = self._onnx_model(**encoded)
            logits = outputs.logits
            if getattr(logits, "ndim", 1) == 2 and logits.shape[1] == 1:
                return [float(x) for x in logits[:, 0]]
            if getattr(logits, "ndim", 1) == 2 and logits.shape[1] >= 2:
                return [float(x) for x in logits[:, -1]]
            return [float(x) for x in logits]

        raw = self._model.predict(pairs, show_progress_bar=False)
        return [float(x) for x in raw]


def get_reranker(
    *,
    model_name: str | None = None,
    max_length: int | None = None,
    device: str | None = None,
    use_onnx: bool | None = None,
) -> CrossEncoderReranker | None:
    """Return the cached cross-encoder reranker, or ``None`` if unavailable."""
    global _RERANKER_SINGLETON, _RERANKER_FAILURE

    if not getattr(settings, "enable_reranker", False):
        return None
    resolved_model = str(model_name or getattr(settings, "reranker_model", DEFAULT_RERANKER_MODEL))
    resolved_len = int(
        max_length or getattr(settings, "reranker_max_length", DEFAULT_RERANKER_MAX_LENGTH)
    )

    with _RERANKER_LOCK:
        if _RERANKER_FAILURE is not None:
            return None
        if _RERANKER_SINGLETON is not None and _RERANKER_SINGLETON.model_name == resolved_model:
            return _RERANKER_SINGLETON
        try:
            _RERANKER_SINGLETON = CrossEncoderReranker(
                resolved_model,
                max_length=resolved_len,
                device=device,
                use_onnx=use_onnx,
            )
            logger.info(
                "Loaded cross-encoder reranker %s (%s on %s)",
                resolved_model,
                _RERANKER_SINGLETON.backend,
                _RERANKER_SINGLETON.device,
            )
            return _RERANKER_SINGLETON
        except Exception as exc:
            _RERANKER_FAILURE = f"Cross-encoder reranker unavailable ({resolved_model}): {exc}"
            logger.warning(_RERANKER_FAILURE)
            return None


def warmup_reranker() -> bool:
    """Warm up the cross-encoder reranker before serving timed requests."""
    reranker = get_reranker()
    if reranker is None:
        return False
    try:
        reranker.score_pairs([("warm up query", "warm up passage")])
        return True
    except Exception as exc:
        logger.warning("Reranker warmup failed: %s", exc)
        return False


def reset_reranker_cache() -> None:
    """Clear singleton reranker and failure cache (used in tests)."""
    global _RERANKER_SINGLETON, _RERANKER_FAILURE
    with _RERANKER_LOCK:
        _RERANKER_SINGLETON = None
        _RERANKER_FAILURE = None


def _candidate_limit(complexity: str, max_candidates: int | None, top_k: int) -> int:
    if max_candidates is not None:
        return max(top_k, int(max_candidates))
    level = complexity.strip().lower()
    if level in {"complex", "multi_hop", "ambiguous"}:
        cap = int(getattr(settings, "reranker_top_n_complex", DEFAULT_RERANKER_TOP_N_COMPLEX))
    else:
        cap = int(getattr(settings, "reranker_top_n_moderate", DEFAULT_RERANKER_TOP_N_MODERATE))
    return max(top_k, cap)


def _record_skip(
    items: list[dict[str, Any]],
    top_k: int,
    reason: str,
    trace: dict[str, Any] | None,
    backend: str,
) -> list[dict[str, Any]]:
    if trace is not None:
        trace["reranker_skipped"] = True
        prev_skips = trace.get("reranker_skip_count", 0)
        trace["reranker_skip_count"] = (prev_skips if isinstance(prev_skips, int) else 0) + 1
        trace["reranker_skip_reason"] = reason
        trace["reranker_candidates_scored"] = 0
        trace["reranker_backend"] = backend
    out: list[dict[str, Any]] = []
    for item in items[:top_k]:
        meta = dict(item.get("metadata") or {})
        meta["reranker_skipped"] = True
        item["metadata"] = meta
        out.append(item)
    return out


def rerank_candidates(
    query_text: str,
    candidates: Sequence[dict[str, Any]],
    *,
    top_k: int = 5,
    targets: Sequence[str] = (),
    apply_diversity: bool = False,
    complexity: str = "moderate",
    margin: float | None = None,
    max_candidates: int | None = None,
    reranker: Any | None = None,
    trace: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Cascade-gate and rerank *candidates* while preserving target-doc coverage."""
    items = [dict(c) for c in candidates]
    if not items or top_k < 1:
        return []

    model = reranker if reranker is not None else get_reranker()
    backend = str(getattr(model, "backend", "unavailable")) if model is not None else "unavailable"
    if model is None:
        return _record_skip(items, top_k, "model_unavailable", trace, backend)

    if len(items) <= 1:
        return _record_skip(items, top_k, "single_candidate", trace, backend)

    resolved_margin = (
        float(getattr(settings, "reranker_cascade_margin", DEFAULT_RERANKER_CASCADE_MARGIN))
        if margin is None
        else float(margin)
    )
    top1_score = float(items[0].get("score") or items[0].get("blended_score") or 0.0)
    top2_score = float(items[1].get("score") or items[1].get("blended_score") or 0.0)
    target_set = set(targets)
    top_docs = {
        str((item.get("metadata") or {}).get("document_id") or "") for item in items[:top_k]
    }
    targets_covered = not target_set or target_set.issubset(top_docs)

    if (top1_score - top2_score) >= resolved_margin and targets_covered:
        return _record_skip(items, top_k, "confident_margin", trace, backend)

    pool_limit = _candidate_limit(complexity, max_candidates, top_k)
    pool = items[:pool_limit]
    pairs = [(query_text, _compact_passage(str(item.get("text") or ""))) for item in pool]

    try:
        scores = model.score_pairs(pairs)
    except Exception as exc:
        logger.warning("Reranker inference failed; falling back to hybrid ranking: %s", exc)
        return _record_skip(items, top_k, "inference_failed", trace, backend)

    if len(scores) != len(pool):
        return _record_skip(items, top_k, "invalid_scores", trace, backend)

    if trace is not None:
        trace["reranker_skipped"] = False
        prev_skips = trace.get("reranker_skip_count", 0)
        trace["reranker_skip_count"] = prev_skips if isinstance(prev_skips, int) else 0
        trace["reranker_skip_reason"] = None
        trace["reranker_candidates_scored"] = len(pool)
        trace["reranker_backend"] = backend

    total_cands = max(1, len(pool))
    ce_order = sorted(range(total_cands), key=lambda i: float(scores[i]), reverse=True)
    ce_ranks = {idx: rank for rank, idx in enumerate(ce_order)}
    scored: list[tuple[float, float, int, dict[str, Any]]] = []
    for prior_rank, (item, r_score) in enumerate(zip(pool, scores, strict=True)):
        updated = dict(item)
        ce_logit = float(r_score)
        c_rank = ce_ranks[prior_rank]
        prior_rrf = 1.0 / (12.0 + prior_rank)
        ce_rrf = 1.35 / (12.0 + c_rank)
        if ce_logit < -7.5:
            prior_rrf *= 0.45
        blended = prior_rrf + ce_rrf
        updated["rerank_score"] = ce_logit
        updated["blended_score"] = round(blended, 6)
        meta = dict(updated.get("metadata") or {})
        meta["reranked"] = True
        updated["metadata"] = meta
        scored.append((blended, ce_logit, -prior_rank, updated))

    scored.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
    ranked_items = [row[3] for row in scored]

    if not apply_diversity:
        return ranked_items[:top_k]

    chosen: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    doc_counts: dict[str, int] = defaultdict(int)
    top_ce_score = float(ranked_items[0].get("rerank_score", 0.0))

    if len(target_set) >= 2:
        for t_did in targets:
            for item in ranked_items:
                cid = str(item.get("chunk_id") or "")
                did = str((item.get("metadata") or {}).get("document_id") or "")
                if did == t_did and cid not in seen_cids:
                    chosen.append(item)
                    seen_cids.add(cid)
                    doc_counts[did] += 1
                    break
            if len(chosen) >= top_k:
                return chosen[:top_k]

    cap = max(2, (top_k + 1) // 2)
    for item in ranked_items:
        cid = str(item.get("chunk_id") or "")
        if cid in seen_cids:
            continue
        did = str((item.get("metadata") or {}).get("document_id") or "")
        r_score = float(item.get("rerank_score", 0.0))
        if doc_counts[did] < cap and (
            len(chosen) == 0 or r_score >= top_ce_score - 6.0 or doc_counts[did] == 0
        ):
            chosen.append(item)
            seen_cids.add(cid)
            doc_counts[did] += 1
            if len(chosen) >= top_k:
                return chosen[:top_k]

    for item in ranked_items:
        cid = str(item.get("chunk_id") or "")
        if cid not in seen_cids:
            chosen.append(item)
            seen_cids.add(cid)
            if len(chosen) >= top_k:
                break
    return chosen[:top_k]


__all__ = [
    "CrossEncoderReranker",
    "DEFAULT_RERANKER_CASCADE_MARGIN",
    "DEFAULT_RERANKER_MAX_LENGTH",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_RERANKER_TOP_N_COMPLEX",
    "DEFAULT_RERANKER_TOP_N_MODERATE",
    "get_reranker",
    "rerank_candidates",
    "reset_reranker_cache",
    "warmup_reranker",
]
