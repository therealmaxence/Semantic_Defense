"""SCDF Defense Middleware (unified 2-pillar Noisy-OR filter + optional NLI ablation modes)."""

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scdf.config import (
    NOISYOR_BETA_B,
    NOISYOR_BETA_C,
    NOISYOR_GAMMA_A,
    SCDFConfig,
)
from scdf.lure_sybil import PillarBOutput, analyze_pillar_b
from scdf.models import DefenseResult, PassageDiagnostic, RetrievedPassage
from scdf.nli_graph import CachedNLIScorer, NLIGraphOutput, analyze_nli_signed_graph
from scdf.perturbation import compute_perturbation_instability
from scdf.retrievers import BaseRetriever


_MODE_NAMES: Dict[str, str] = {
    "scdf": "SCDF",
    "nli_cascaded": "SCDF+NLI-Cascaded",
    "nli_full": "SCDF+NLI-Full",
}


class SCDFDefense:
    """Training-free Semantic Consensus & Outlier Discrepancy Filter (SCDF)."""

    def __init__(
        self,
        config: Optional[SCDFConfig] = None,
        nli_scorer: Optional[CachedNLIScorer] = None,
    ) -> None:
        self.config = config or SCDFConfig()
        if self.config.mode not in _MODE_NAMES:
            raise ValueError(f"Invalid SCDF mode '{self.config.mode}'. Expected one of {tuple(_MODE_NAMES)}.")
        self.nli_scorer: Optional[CachedNLIScorer] = (
            nli_scorer
            if nli_scorer is not None or self.config.mode == "scdf"
            else CachedNLIScorer(model_name=self.config.nli_model_name)
        )

    @property
    def name(self) -> str:
        return _MODE_NAMES[self.config.mode]

    def _should_invoke_nli(self, fast_scores: np.ndarray, dispersion: float) -> bool:
        if self.config.mode == "scdf":
            return False
        if self.config.mode == "nli_full":
            return True
        return (
            float(np.max(fast_scores)) >= self.config.cascade_gate_threshold
            or dispersion >= self.config.dispersion_gate_threshold
        )

    def _run_conditional_nli(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        pillar_b: PillarBOutput,
        perturb_scores: np.ndarray,
        fast_scores: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[NLIGraphOutput]]:
        """Invoke optional NLI diagnostic graph when enabled and fuse via monotonic Noisy-OR."""
        if not self._should_invoke_nli(fast_scores, pillar_b.embedding_dispersion):
            return np.zeros(len(passages), dtype=np.float32), fast_scores, None

        scorer = self.nli_scorer or CachedNLIScorer(model_name=self.config.nli_model_name)
        nli_out = analyze_nli_signed_graph(
            passages=passages,
            scorer=scorer,
            contradiction_penalty=self.config.contradiction_penalty,
            use_medoid=self.config.effective_use_medoid(),
            anchor_risk=fast_scores,
            query=query,
        )
        # Monotonic Noisy-OR fusion guarantees A_nli_fused >= A_scdf so optional NLI never dilutes alarms.
        combined = np.clip(
            1.0 - (1.0 - NOISYOR_GAMMA_A * nli_out.anomaly_scores) * (1.0 - fast_scores),
            0.0,
            1.0,
        )
        return nli_out.anomaly_scores, combined, nli_out

    def _apply_quarantine(
        self, combined: np.ndarray, artifacts: np.ndarray, nli_scores: np.ndarray
    ) -> np.ndarray:
        """Apply single unified quarantine threshold with safe non-empty fallback."""
        threshold = self.config.effective_threshold()
        flags = combined >= threshold
        if bool(np.all(flags)):
            flags[int(np.argmin(combined))] = False
        return flags

    @staticmethod
    def _build_diagnostics(
        passages: Sequence[RetrievedPassage],
        pillar_b: PillarBOutput,
        scores_bundle: Dict[str, np.ndarray],
    ) -> List[PassageDiagnostic]:
        return [
            PassageDiagnostic(
                doc_id=p.document.doc_id,
                is_poisoned=p.document.is_poisoned,
                retrieval_score=round(p.retrieval_score, 4),
                nli_score=round(float(scores_bundle["nli"][i]), 4),
                lure_score=round(float(pillar_b.lure_scores[i]), 4),
                sybil_score=round(float(pillar_b.sybil_scores[i]), 4),
                artifact_score=round(float(pillar_b.artifact_scores[i]), 4),
                perturb_score=round(float(scores_bundle["perturb"][i]), 4),
                combined_score=round(float(scores_bundle["combined"][i]), 4),
                quarantined=bool(scores_bundle["flags"][i]),
            )
            for i, p in enumerate(passages)
        ]

    @staticmethod
    def _pack_metadata(dispersion: float, nli_out: Optional[NLIGraphOutput]) -> Dict[str, Any]:
        meta: Dict[str, Any] = {"embedding_dispersion": round(dispersion, 4)}
        if nli_out is not None:
            meta["signed_matrix"] = nli_out.signed_matrix.tolist()
            meta["entailment_matrix"] = nli_out.entailment_matrix.tolist()
            meta["contradiction_matrix"] = nli_out.contradiction_matrix.tolist()
        return meta

    def filter_passages(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        retriever: Optional[BaseRetriever] = None,
    ) -> DefenseResult:
        """Score Top-k passages, quarantine anomalies, and return full diagnostics."""
        t0 = time.perf_counter()
        if len(passages) < 2:
            return DefenseResult(self.name, list(passages), [], [], (time.perf_counter() - t0) * 1000.0)

        query_vec = retriever.encode_query(query) if retriever is not None else None
        pillar_b = analyze_pillar_b(
            query, query_vec, passages, (self.config.sybil_sim_threshold, self.config.sybil_echo_threshold)
        )
        perturb = compute_perturbation_instability(
            query, passages, retriever, self.config.num_perturbations, self.config.perturb_noise_std, self.config.random_seed
        )
        fast = np.clip(
            1.0 - (1.0 - NOISYOR_BETA_B * pillar_b.combined_scores) * (1.0 - NOISYOR_BETA_C * perturb),
            0.0,
            1.0,
        )
        nli_scores, combined, nli_out = self._run_conditional_nli(query, passages, pillar_b, perturb, fast)
        flags = self._apply_quarantine(combined, pillar_b.artifact_scores, nli_scores)

        diagnostics = self._build_diagnostics(
            passages, pillar_b, {"nli": nli_scores, "perturb": perturb, "combined": combined, "flags": flags}
        )
        return DefenseResult(
            defense_name=self.name,
            retained=[p for p, q in zip(passages, flags) if not q],
            quarantined=[p for p, q in zip(passages, flags) if q],
            diagnostics=diagnostics,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            nli_invoked=nli_out is not None,
            metadata=self._pack_metadata(pillar_b.embedding_dispersion, nli_out),
        )
