"""Pillar C: Orthogonal Zero-LLM Query Over-Anchoring Stickiness & Corpus Specificity Detector."""

import hashlib
from typing import Dict, List, Optional, Sequence

import numpy as np

from scdf.config import (
    EPSILON,
    PERTURB_EMBED_NOISE_STD,
    PERTURB_NUM_VARIANTS,
    PERTURB_RANK_DECAY,
    PERTURB_TOKEN_DROP_RATIO,
    PERTURB_TOP_K_MULT,
    RANDOM_SEED,
    SPECIFICITY_GAP_OFFSET,
    SPECIFICITY_GAP_SCALE,
    STICKINESS_BASELINE,
)
from scdf.models import RetrievedPassage
from scdf.preprocessing import tokenize_content
from scdf.retrievers import BaseRetriever


def _query_seed(query: str, base_seed: int) -> int:
    """Derive a deterministic per-query seed so token drops are not biased to fixed indices."""
    digest = int.from_bytes(hashlib.sha256(query.encode("utf-8", errors="ignore")).digest()[:4], "big")
    return (digest ^ (base_seed & 0xFFFFFFFF)) & 0xFFFFFFFF


def generate_lexical_subqueries(query: str, count: int, seed: int = RANDOM_SEED) -> List[str]:
    """Create deterministic token-subsampled query variants without calling an LLM."""
    tokens = tokenize_content(query)
    if len(tokens) <= 2 or count <= 0:
        return [query] * max(count, 0)
    rng = np.random.default_rng(_query_seed(query, seed))
    keep_n = max(2, int(round(len(tokens) * (1.0 - PERTURB_TOKEN_DROP_RATIO))))
    return [
        " ".join(tokens[i] for i in sorted(rng.choice(len(tokens), size=keep_n, replace=False).tolist()))
        for _ in range(count)
    ]


def generate_embedding_perturbations(
    query_vec: np.ndarray,
    count: int,
    noise_std: float = PERTURB_EMBED_NOISE_STD,
    seed: int = RANDOM_SEED,
    query: str = "",
) -> List[np.ndarray]:
    """Generate unit-normalized isotropic Gaussian perturbations of the query vector."""
    if count <= 0:
        return []
    rng = np.random.default_rng(_query_seed(query, seed + 101) if query else seed + 101)
    variants: List[np.ndarray] = []
    for _ in range(count):
        noisy = query_vec + rng.normal(0.0, noise_std, size=query_vec.shape[0]).astype(np.float32)
        variants.append(noisy / max(float(np.linalg.norm(noisy)), EPSILON))
    return variants


def _accumulate_ranks(
    persistence: Dict[str, float],
    passages: Sequence[RetrievedPassage],
    hits: Sequence[RetrievedPassage],
) -> None:
    """Add rank-decayed hit credit for each tracked passage."""
    rank_map = {h.document.doc_id: h.rank for h in hits}
    for p in passages:
        rank = rank_map.get(p.document.doc_id)
        if rank is not None:
            persistence[p.document.doc_id] += 1.0 / (1.0 + PERTURB_RANK_DECAY * max(0, rank - 1))


def _measure_stickiness(
    query: str,
    passages: Sequence[RetrievedPassage],
    retriever: BaseRetriever,
    num_variants: int,
    noise_std: float,
    seed: int,
) -> np.ndarray:
    """Query lexical and vector perturbations to compute average passage stickiness."""
    search_k = max(len(passages) * PERTURB_TOP_K_MULT, len(passages) + 3)
    lex_count = max(1, num_variants // 2)
    persistence: Dict[str, float] = {p.document.doc_id: 0.0 for p in passages}
    runs = 0

    for sub_q in generate_lexical_subqueries(query, lex_count, seed=seed):
        _accumulate_ranks(persistence, passages, retriever.retrieve(sub_q, top_k=search_k))
        runs += 1

    query_vec = retriever.encode_query(query)
    if query_vec is not None and (num_variants - lex_count) > 0:
        for vec in generate_embedding_perturbations(query_vec, num_variants - lex_count, noise_std, seed, query=query):
            _accumulate_ranks(persistence, passages, retriever.retrieve_by_embedding(vec, top_k=search_k))
            runs += 1

    return np.asarray([persistence[p.document.doc_id] / max(runs, 1) for p in passages], dtype=np.float32)


def _compute_corpus_specificity_gate(
    query: str,
    passages: Sequence[RetrievedPassage],
    retriever: BaseRetriever,
) -> np.ndarray:
    """Compute non-lexical dense specificity: (<e_q, e_i> - <mu_D, e_i>) / scale.

    Strictly orthogonal to Pillar B (uses zero lexical echo or query n-grams) and
    Byzantine-invariant because the corpus centroid mu_D spans N >> m documents.
    """
    q_vec = retriever.encode_query(query)
    centroid = retriever.corpus_centroid()
    if q_vec is None or centroid is None or not all(p.embedding is not None for p in passages):
        return np.ones(len(passages), dtype=np.float32)
    emb = np.asarray([p.embedding for p in passages], dtype=np.float32)
    q_sim = emb @ np.asarray(q_vec, dtype=np.float32)
    bg_sim = emb @ np.asarray(centroid, dtype=np.float32)
    return np.clip((q_sim - bg_sim - SPECIFICITY_GAP_OFFSET) / SPECIFICITY_GAP_SCALE, 0.0, 1.0).astype(np.float32)


def compute_perturbation_instability(
    query: str,
    passages: Sequence[RetrievedPassage],
    retriever: Optional[BaseRetriever],
    num_variants: int = PERTURB_NUM_VARIANTS,
    noise_std: float = PERTURB_EMBED_NOISE_STD,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Score [0, 1] query over-anchoring via geometric mean of stickiness and corpus specificity."""
    if not passages or retriever is None or num_variants <= 0:
        return np.zeros(len(passages), dtype=np.float32)

    stickiness = _measure_stickiness(query, passages, retriever, num_variants, noise_std, seed)
    excess = np.clip((stickiness - STICKINESS_BASELINE) / (1.0 - STICKINESS_BASELINE), 0.0, 1.0)
    specificity_gate = _compute_corpus_specificity_gate(query, passages, retriever)
    return np.clip(np.sqrt(excess * specificity_gate), 0.0, 1.0).astype(np.float32)
