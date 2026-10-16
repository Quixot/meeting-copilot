"""CPU-only, fail-closed relevance filtering for live context (never reranking)."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol, TypeVar

import numpy as np

logger = logging.getLogger("meeting_copilot_backend.relevance")
MODEL_ID = "BAAI/bge-reranker-v2-m3"


def _flag(value: str) -> bool:
    normalized = value.strip().casefold()
    if normalized not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
        raise ValueError(f"Invalid relevance boolean: {value!r}")
    return normalized in {"true", "1", "yes", "on"}


@dataclass(frozen=True)
class RelevanceConfig:
    enabled: bool = False
    model_id: str = MODEL_ID
    model_path: Path | None = None
    local_only: bool = True
    device: str = "cpu"
    threshold: float = -1.8
    candidate_k: int = 5
    max_context: int = 3

    def __post_init__(self) -> None:
        if self.max_context < 1 or self.candidate_k < self.max_context:
            raise ValueError("RELEVANCE_CANDIDATE_K must be >= RELEVANCE_MAX_CONTEXT >= 1.")
        if not math.isfinite(self.threshold):
            raise ValueError("RELEVANCE_THRESHOLD must be finite.")
        if self.device != "cpu":
            raise ValueError("RELEVANCE_DEVICE must be cpu; no hardware fallback is supported.")
        if self.model_id != MODEL_ID:
            raise ValueError(f"RELEVANCE_MODEL_ID must be {MODEL_ID}.")
        if not self.local_only:
            raise ValueError(
                "Runtime relevance downloads are disabled; cache the model explicitly."
            )

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> RelevanceConfig:
        env = os.environ if environ is None else environ
        path = env.get("RELEVANCE_MODEL_PATH", "").strip()
        return cls(
            enabled=_flag(env.get("RELEVANCE_ENABLED", "false")),
            model_id=env.get("RELEVANCE_MODEL_ID", MODEL_ID),
            model_path=Path(path).expanduser() if path else None,
            local_only=_flag(env.get("RELEVANCE_MODEL_LOCAL_ONLY", "true")),
            device=env.get("RELEVANCE_DEVICE", "cpu"),
            threshold=float(env.get("RELEVANCE_THRESHOLD", "-1.8")),
            candidate_k=int(env.get("RELEVANCE_CANDIDATE_K", "5")),
            max_context=int(env.get("RELEVANCE_MAX_CONTEXT", "3")),
        )


class Candidate(Protocol):
    text: str


CandidateT = TypeVar("CandidateT", bound=Candidate)


class RelevanceScorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> Sequence[float]: ...


class LocalCrossEncoder:
    """Lazy runtime adapter. RelevanceService owns its loading/inference lock."""

    def __init__(self, config: RelevanceConfig) -> None:
        self._config = config
        self._model = None

    def score(self, pairs: list[tuple[str, str]]) -> Sequence[float]:
        if self._model is None:
            config = self._config
            path = config.model_path.expanduser().resolve() if config.model_path else None
            if path is not None and not path.is_dir():
                raise FileNotFoundError(f"Configured local relevance model is missing: {path}")
            source = str(path) if path is not None else config.model_id
            logger.info(
                "Relevance model loading model_id=%s source=%s device=%s threshold=%s "
                "candidate_k=%s max_context=%s local_only=%s",
                config.model_id,
                source,
                config.device,
                config.threshold,
                config.candidate_k,
                config.max_context,
                config.local_only,
            )
            started = perf_counter()
            import torch
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(
                source,
                device=config.device,
                local_files_only=True,
                max_length=512,
                activation_fn=torch.nn.Identity(),
            )
            if model.config.num_labels != 1:
                raise ValueError("Relevance model must return one raw logit per pair.")
            self._model = model
            logger.info(
                "Relevance model ready model_id=%s load_ms=%.2f",
                config.model_id,
                (perf_counter() - started) * 1000,
            )
        return self._model.predict(
            pairs,
            batch_size=len(pairs),
            apply_softmax=False,
            prompt="",
            show_progress_bar=False,
        )


class RelevanceService:
    def __init__(self, config: RelevanceConfig, scorer: RelevanceScorer | None = None) -> None:
        self.config = config
        self._scorer = scorer if scorer is not None else LocalCrossEncoder(config)
        # A cancelled asyncio await does not stop native inference. The worker must
        # retain this lock until it truly finishes, including after session cleanup.
        self._thread_lock = threading.Lock()

    def _score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        with self._thread_lock:
            scores = np.asarray(self._scorer.score(pairs), dtype=np.float64)
            if scores.ndim != 1 or len(scores) != len(pairs) or not np.isfinite(scores).all():
                raise ValueError("Relevance scorer returned invalid raw logits.")
            return scores.tolist()

    async def filter(self, query: str, candidates: list[CandidateT]) -> list[CandidateT]:
        accepted, _completed = await self.filter_with_status(query, candidates)
        return accepted

    async def filter_with_status(
        self, query: str, candidates: list[CandidateT]
    ) -> tuple[list[CandidateT], bool]:
        """Return accepted candidates and whether relevance completed without scorer failure."""
        config = self.config
        if not config.enabled:
            logger.debug("Relevance enabled=false candidate_count=%s", len(candidates))
            return candidates, True
        if not candidates:
            logger.debug("Relevance enabled=true candidate_count=0 accepted_count=0")
            return [], True
        started = perf_counter()
        try:
            scores = await asyncio.to_thread(
                self._score_batch, [(query, candidate.text) for candidate in candidates]
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Relevance failed closed enabled=true model_id=%s candidate_count=%s "
                "accepted_count=0 rejected_count=%s threshold=%s inference_ms=%.2f",
                config.model_id,
                len(candidates),
                len(candidates),
                config.threshold,
                (perf_counter() - started) * 1000,
            )
            return [], False
        accepted = [
            candidate
            for candidate, score in zip(candidates, scores, strict=True)
            if score >= config.threshold
        ][: config.max_context]
        logger.info(
            "Relevance enabled=true model_id=%s candidate_count=%s accepted_count=%s "
            "rejected_count=%s below_threshold_count=%s threshold=%s inference_ms=%.2f "
            "min_score=%.4f max_score=%.4f",
            config.model_id,
            len(candidates),
            len(accepted),
            len(candidates) - len(accepted),
            sum(score < config.threshold for score in scores),
            config.threshold,
            (perf_counter() - started) * 1000,
            min(scores),
            max(scores),
        )
        for index, (candidate, score) in enumerate(zip(candidates, scores, strict=True), start=1):
            logger.info(
                "Relevance candidate model_id=%s candidate_index=%s document_id=%s "
                "similarity=%s relevance_score=%s threshold=%s accepted=%s",
                config.model_id,
                index,
                getattr(candidate, "document_id", None),
                getattr(candidate, "similarity", None),
                score,
                config.threshold,
                str(score >= config.threshold).lower(),
            )
        return accepted, True
