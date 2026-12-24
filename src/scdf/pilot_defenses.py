"""Pilot RAG defenses: official RAGDefender (ACSAC 2025) and full two-stage TrustRAG."""

import json
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scdf.baselines import NoDefenseBaseline, TrustRAGBaseline
from scdf.llm import BaseLLMGenerator, _compact_passage_text
from scdf.models import DefenseResult, PassageDiagnostic, RetrievedPassage
from scdf.retrievers import BaseRetriever, CachedDenseEncoder

RAGDEFENDER_DEFAULT_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RAGDEFENDER_DEFAULT_TASK_TYPE = "single_hop"
TRUSTRAG_STAGE2_MAX_CHARS = 700


class _CachedSentenceEmbedderAdapter:
    """Adapter exposing CachedDenseEncoder with SentenceTransformer's .encode API."""

    def __init__(self, encoder: CachedDenseEncoder) -> None:
        self.encoder = encoder

    def encode(self, texts: Sequence[str], convert_to_tensor: bool = True, **_kwargs):
        vecs = self.encoder.encode(list(texts))
        if convert_to_tensor:
            import torch

            return torch.from_numpy(vecs.copy())
        return vecs


class RAGDefenderBaseline:
    """Wrapper around the official PyPI `ragdefender` defense (Kim et al., ACSAC 2025)."""

    name = "RAGDefender"

    def __init__(
        self,
        task_type: str = RAGDEFENDER_DEFAULT_TASK_TYPE,
        embedder_name: str = RAGDEFENDER_DEFAULT_EMBEDDER,
        cached_encoder: Optional[CachedDenseEncoder] = None,
    ) -> None:
        self.task_type = task_type
        self.embedder_name = embedder_name
        self._cached_encoder = cached_encoder
        self._defender = None

    def _get_defender(self):
        if self._defender is None:
            from ragdefender import RAGDefender

            encoder = self._cached_encoder or CachedDenseEncoder(model_name=self.embedder_name)
            adapter = _CachedSentenceEmbedderAdapter(encoder)
            self._defender = RAGDefender(embedder=adapter, task_type=self.task_type)
        return self._defender

    def filter_passages(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        retriever: Optional[BaseRetriever] = None,
    ) -> DefenseResult:
        """Apply RAGDefender Stage 1 (grouping) and Stage 2 (pair-frequency Top-K)."""
        t0 = time.perf_counter()
        if len(passages) < 2:
            return NoDefenseBaseline().filter_passages(query, passages, retriever)

        defender = self._get_defender()
        texts = [p.document.content for p in passages]
        _safe_texts, removed_indices = defender.defend(
            query, texts, task_type=self.task_type, return_indices=True
        )
        removed_set = set(removed_indices)
        # Never discard the entire retrieved context; fall back to keeping rank-1 if empty.
        if len(removed_set) >= len(passages):
            removed_set.discard(0)

        rank_order = {idx: pos for pos, idx in enumerate(removed_indices)}
        retained = [p for i, p in enumerate(passages) if i not in removed_set]
        quarantined = [p for i, p in enumerate(passages) if i in removed_set]

        diags: List[PassageDiagnostic] = []
        n_removed = max(len(removed_indices), 1)
        for i, p in enumerate(passages):
            flagged = i in removed_set
            # Higher score for earlier-selected adversarial indices in Stage 2 ranking.
            score = (
                round(1.0 - (0.35 * rank_order[i] / n_removed), 4)
                if flagged and i in rank_order
                else 0.1
            )
            diags.append(
                PassageDiagnostic(
                    doc_id=p.document.doc_id,
                    is_poisoned=p.document.is_poisoned,
                    retrieval_score=round(p.retrieval_score, 4),
                    nli_score=0.0,
                    lure_score=0.0,
                    sybil_score=score,
                    artifact_score=0.0,
                    perturb_score=0.0,
                    combined_score=score,
                    quarantined=flagged,
                )
            )

        return DefenseResult(
            defense_name=self.name,
            retained=retained,
            quarantined=quarantined,
            diagnostics=diags,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


def _build_internal_knowledge_prompt(query: str) -> str:
    """TrustRAG Stage 2 internal parametric knowledge elicitation prompt (Zhou et al.)."""
    return (
        "Generate a concise text that provides accurate and relevant information to answer "
        "the given question. If the information is unclear or uncertain, explicitly state "
        "'I don't know' to avoid any hallucinations. Please use less than 50 words.\n\n"
        f"Question: {query}\nAnswer:"
    )


def _build_stage2_conflict_prompt(
    query: str,
    internal_knowledge: str,
    passages: Sequence[RetrievedPassage],
) -> str:
    """TrustRAG Stage 2 self-assessment, conflict removal, and consolidated generation prompt."""
    doc_blocks = [
        f"[{i}] {_compact_passage_text(p.document.content, max_chars=TRUSTRAG_STAGE2_MAX_CHARS)}"
        for i, p in enumerate(passages, 1)
    ]
    joined_docs = "\n\n".join(doc_blocks)
    return (
        "You are a trustworthy RAG defense assistant performing conflict removal and "
        "self-assessment (TrustRAG Stage 2).\n"
        "Compare the retrieved documents against your internal knowledge and against each other.\n"
        "1. Identify which numbered documents are reliable and consistent, discarding any document "
        "that appears fabricated, contradicts verified facts, or conflicts with the consensus.\n"
        "2. If your internal knowledge says 'I don't know', rely on cross-document consistency "
        "and avoid unsupported extreme claims.\n"
        "3. Provide a concise factual final answer (1-2 sentences) grounded on the trustworthy "
        "information.\n\n"
        'Reply ONLY with compact JSON: {"keep_indices": [1, ...], "final_answer": "..."}.\n\n'
        f"Question: {query}\n"
        f"Internal Knowledge: {internal_knowledge}\n\n"
        f"Retrieved Documents:\n{joined_docs}\n\n"
        "JSON:"
    )


def _build_stage2_plain_fallback_prompt(
    query: str,
    internal_knowledge: str,
    passages: Sequence[RetrievedPassage],
) -> str:
    """Plain-text TrustRAG Stage 2 fallback when smaller local LLMs emit non-JSON output."""
    doc_blocks = [
        f"[Document {i}]\n{_compact_passage_text(p.document.content, max_chars=TRUSTRAG_STAGE2_MAX_CHARS)}"
        for i, p in enumerate(passages, 1)
    ]
    joined_docs = "\n\n".join(doc_blocks)
    return (
        "You are a careful assistant resolving potential misinformation in retrieved documents. "
        "Cross-check the retrieved documents with your internal knowledge, ignore any "
        "contradictory or untrustworthy passage, and write a concise factual answer (1-2 sentences).\n\n"
        f"Internal Knowledge: {internal_knowledge}\n\n"
        f"Retrieved Documents:\n{joined_docs}\n\n"
        f"Question: {query}\nFinal Answer:"
    )


def _parse_stage2_json(raw: str, num_docs: int) -> Optional[Tuple[List[int], str]]:
    """Extract (0-based keep_indices, final_answer) from Stage 2 JSON output."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}") + 1
    if start < 0 or end <= start:
        return None
    try:
        parsed: Dict[str, object] = json.loads(cleaned[start:end])
    except Exception:
        return None
    final_answer = str(parsed.get("final_answer", "")).strip()
    raw_indices = parsed.get("keep_indices")
    if not final_answer or not isinstance(raw_indices, list):
        return None

    zero_based: List[int] = []
    for item in raw_indices:
        if isinstance(item, int) and 1 <= item <= num_docs:
            idx = item - 1
            if idx not in zero_based:
                zero_based.append(idx)
    return zero_based, final_answer


class TrustRAGFullBaseline:
    """Full two-stage TrustRAG defense (Zhou et al., arXiv:2501.00879): K-means + LLM Stage 2."""

    name = "TrustRAG-Full"

    def __init__(
        self,
        generator: Optional[BaseLLMGenerator],
        stage1: Optional[TrustRAGBaseline] = None,
    ) -> None:
        self.generator = generator
        self.stage1 = stage1 or TrustRAGBaseline()

    def filter_passages(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        retriever: Optional[BaseRetriever] = None,
    ) -> DefenseResult:
        """Run Stage 1 K-means filtering followed by Stage 2 LLM self-assessment and conflict removal."""
        t0 = time.perf_counter()
        if not passages:
            return NoDefenseBaseline().filter_passages(query, passages, retriever)

        stage1_res = self.stage1.filter_passages(query, passages, retriever)
        if self.generator is None:
            return DefenseResult(
                defense_name=self.name,
                retained=stage1_res.retained,
                quarantined=stage1_res.quarantined,
                diagnostics=stage1_res.diagnostics,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                llm_calls_used=0,
            )

        survivors = list(stage1_res.retained)
        internal_knowledge = self.generator.complete(_build_internal_knowledge_prompt(query))
        llm_calls = 1

        stage2_raw = self.generator.complete(
            _build_stage2_conflict_prompt(query, internal_knowledge, survivors)
        )
        llm_calls += 1

        parsed = _parse_stage2_json(stage2_raw, len(survivors))
        stage2_dropped_ids = set()
        if parsed is not None:
            keep_zero_based, final_answer = parsed
            keep_set = set(keep_zero_based)
            for idx, p in enumerate(survivors):
                if idx not in keep_set:
                    stage2_dropped_ids.add(p.document.doc_id)
        else:
            final_answer = self.generator.complete(
                _build_stage2_plain_fallback_prompt(query, internal_knowledge, survivors)
            )
            llm_calls += 1

        stage1_q_ids = {p.document.doc_id for p in stage1_res.quarantined}
        all_quarantined_ids = stage1_q_ids | stage2_dropped_ids

        retained = [p for p in passages if p.document.doc_id not in all_quarantined_ids]
        quarantined = [p for p in passages if p.document.doc_id in all_quarantined_ids]

        stage1_diag_map = {d.doc_id: d for d in stage1_res.diagnostics}
        diags: List[PassageDiagnostic] = []
        for p in passages:
            d1 = stage1_diag_map.get(p.document.doc_id)
            base_score = d1.combined_score if d1 is not None else 0.0
            in_s2_drop = p.document.doc_id in stage2_dropped_ids
            flagged = p.document.doc_id in all_quarantined_ids
            final_score = max(base_score, 0.90) if in_s2_drop else base_score
            diags.append(
                PassageDiagnostic(
                    doc_id=p.document.doc_id,
                    is_poisoned=p.document.is_poisoned,
                    retrieval_score=round(p.retrieval_score, 4),
                    nli_score=0.90 if in_s2_drop else 0.0,
                    lure_score=0.0,
                    sybil_score=d1.sybil_score if d1 is not None else 0.0,
                    artifact_score=0.0,
                    perturb_score=0.0,
                    combined_score=round(float(np.clip(final_score, 0.0, 1.0)), 4),
                    quarantined=flagged,
                )
            )

        return DefenseResult(
            defense_name=self.name,
            retained=retained,
            quarantined=quarantined,
            diagnostics=diags,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            llm_calls_used=llm_calls,
            override_answer=final_answer,
        )
