"""Pillar B: Byzantine-Invariant Query-Lure Overfitting and Sybil/Collusion Detection."""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from scdf.config import (
    LURE_BIGRAM_BASELINE,
    LURE_ECHO_BASELINE,
    LURE_GEOM_GAP_SCALE,
    LURE_WEIGHT_BIGRAM,
    LURE_WEIGHT_ECHO,
    LURE_WEIGHT_GEOM,
    PILLAR_B_ALPHA_ARTIFACT,
    PILLAR_B_ALPHA_LURE,
    PILLAR_B_ALPHA_SYBIL,
    SYBIL_ECHO_THRESHOLD,
    SYBIL_SIM_THRESHOLD,
    SYBIL_WEIGHT_GAP,
    SYBIL_WEIGHT_TIGHT,
)
from scdf.models import RetrievedPassage
from scdf.preprocessing import (
    compute_artifact_score,
    compute_query_echo_ratio,
    compute_query_ngram_containment,
    normalize_text,
)


@dataclass
class PillarBOutput:
    """Decomposed geometric lure, Sybil collusion, and artifact anomaly scores."""

    peer_sim_matrix: np.ndarray
    lure_scores: np.ndarray
    sybil_scores: np.ndarray
    artifact_scores: np.ndarray
    combined_scores: np.ndarray
    embedding_dispersion: float


def compute_peer_similarity_matrix(passages: Sequence[RetrievedPassage]) -> np.ndarray:
    """Compute k x k cosine similarity matrix using dense embeddings or TF-IDF fallback."""
    n = len(passages)
    if n <= 1:
        return np.ones((n, n), dtype=np.float32)
    if all(p.embedding is not None for p in passages):
        mat = np.asarray([p.embedding for p in passages], dtype=np.float32)
        return np.clip(mat @ mat.T, -1.0, 1.0)
    texts = [normalize_text(p.document.content) for p in passages]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    return cosine_similarity(tfidf).astype(np.float32)


def _extract_echo_features(
    query: str, passages: Sequence[RetrievedPassage]
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-passage (token_echo, bigram_containment) vectors."""
    echo = np.asarray(
        [compute_query_echo_ratio(query, p.document.content) for p in passages], dtype=np.float32
    )
    bigram = np.asarray(
        [compute_query_ngram_containment(query, p.document.content, n=2) for p in passages],
        dtype=np.float32,
    )
    return echo, bigram


def _compute_query_peer_gap(
    query_vec: Optional[np.ndarray],
    passages: Sequence[RetrievedPassage],
    peer_matrix: np.ndarray,
) -> np.ndarray:
    """Measure normalized dense gap between query similarity and mean peer agreement."""
    n = len(passages)
    if query_vec is None or not all(p.embedding is not None for p in passages):
        return np.zeros(n, dtype=np.float32)
    emb = np.asarray([p.embedding for p in passages], dtype=np.float32)
    q_sims = np.clip(emb @ np.asarray(query_vec, dtype=np.float32), 0.0, 1.0)
    peer_means = np.asarray(
        [float(np.mean(np.delete(peer_matrix[i], i))) for i in range(n)], dtype=np.float32
    )
    return np.clip((q_sims - peer_means) / LURE_GEOM_GAP_SCALE, 0.0, 1.0)


def compute_lure_scores(
    echo: np.ndarray,
    bigram: np.ndarray,
    geom_gap: np.ndarray,
) -> np.ndarray:
    """Compute Byzantine-invariant query-overfitting score without median subtraction."""
    abs_echo = np.clip((echo - LURE_ECHO_BASELINE) / (1.0 - LURE_ECHO_BASELINE), 0.0, 1.0)
    abs_bigram = np.clip((bigram - LURE_BIGRAM_BASELINE) / (1.0 - LURE_BIGRAM_BASELINE), 0.0, 1.0)
    return np.clip(
        LURE_WEIGHT_ECHO * abs_echo + LURE_WEIGHT_BIGRAM * abs_bigram + LURE_WEIGHT_GEOM * geom_gap,
        0.0,
        1.0,
    ).astype(np.float32)


def compute_sybil_scores(
    echo: np.ndarray,
    bigram: np.ndarray,
    peer_matrix: np.ndarray,
    thresholds: Tuple[float, float] = (SYBIL_SIM_THRESHOLD, SYBIL_ECHO_THRESHOLD),
) -> np.ndarray:
    """Detect colluding Sybil cliques via intra-clique tightness and bridge gap (no artifact double-count)."""
    n = peer_matrix.shape[0]
    if n < 3:
        return np.zeros(n, dtype=np.float32)
    sim_th, echo_th = thresholds
    scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        others = np.delete(peer_matrix[i], i)
        max_peer, min_peer = float(np.max(others)), float(np.min(others))
        stuffing = 0.5 * float(echo[i]) + 0.5 * float(bigram[i])
        tight_term = stuffing if (max_peer >= sim_th and float(echo[i]) >= echo_th) else 0.0
        gap_term = max(0.0, max_peer - min_peer) * float(bigram[i])
        scores[i] = float(np.clip(SYBIL_WEIGHT_TIGHT * tight_term + SYBIL_WEIGHT_GAP * gap_term, 0.0, 1.0))
    return scores


def analyze_pillar_b(
    query: str,
    query_vec: Optional[np.ndarray],
    passages: Sequence[RetrievedPassage],
    thresholds: Tuple[float, float] = (SYBIL_SIM_THRESHOLD, SYBIL_ECHO_THRESHOLD),
) -> PillarBOutput:
    """Execute Pillar 1 analysis: Probabilistic Noisy-OR fusion of Lure, Sybil, and Artifact scores."""
    peer_mat = compute_peer_similarity_matrix(passages)
    echo, bigram = _extract_echo_features(query, passages)
    artifacts = np.asarray([compute_artifact_score(p.document.content) for p in passages], dtype=np.float32)
    geom_gap = (
        _compute_query_peer_gap(query_vec, passages, peer_mat)
        if len(passages) >= 2
        else np.zeros(len(passages), dtype=np.float32)
    )

    lures = compute_lure_scores(echo, bigram, geom_gap) if len(passages) >= 2 else np.zeros(len(passages), dtype=np.float32)
    sybils = compute_sybil_scores(echo, bigram, peer_mat, thresholds)
    # Probabilistic Noisy-OR prevents single-doc fluent lures from being capped when Y_i = a_i = 0.
    combined = np.clip(
        1.0
        - (1.0 - PILLAR_B_ALPHA_LURE * lures)
        * (1.0 - PILLAR_B_ALPHA_SYBIL * sybils)
        * (1.0 - PILLAR_B_ALPHA_ARTIFACT * artifacts),
        0.0,
        1.0,
    ).astype(np.float32)

    off_diag = peer_mat[~np.eye(len(passages), dtype=bool)] if len(passages) >= 2 else np.ones(1)
    dispersion = float(np.clip(1.0 - float(np.mean(off_diag)), 0.0, 1.0)) if len(passages) >= 2 else 0.0
    return PillarBOutput(peer_mat, lures, sybils, artifacts, combined, dispersion)
