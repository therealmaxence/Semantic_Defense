"""Pillar A: Anchor-Oriented Bidirectional NLI Signed Consensus Graph."""

import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scdf.config import (
    DEFAULT_NLI_MODEL,
    EPSILON,
    MODEL_CACHE_DB_PATH,
    NLI_ANCHOR_ACTIVATION_GATE,
    NLI_ANCHOR_SPREAD_GATE,
    NLI_ANOMALY_FLOOR,
    NLI_BIDIRECTIONAL,
    NLI_CONTRA_MEAN_WEIGHT,
    NLI_CONTRA_PEAK_WEIGHT,
    NLI_CONTRADICTION_PENALTY,
    NLI_DB_FETCH_BATCH,
    NLI_MAX_CHARS,
    NLI_MEDOID_SPREAD_GATE,
    NLI_MIN_ANCHOR_TRUST,
    NLI_WEIGHT_CONTRADICTION,
    NLI_WEIGHT_DEFICIT,
    NLI_WEIGHT_SPECTRAL,
)
from scdf.models import RetrievedPassage
from scdf.preprocessing import normalize_text, tokenize_content

NLIScorerFn = Callable[[Sequence[Tuple[str, str]]], np.ndarray]


@dataclass
class NLIGraphOutput:
    """Pairwise NLI matrices and derived per-passage Pillar A anomaly scores."""

    entailment_matrix: np.ndarray
    contradiction_matrix: np.ndarray
    signed_matrix: np.ndarray
    contradiction_pressure: np.ndarray
    consensus_deficit: np.ndarray
    spectral_disagreement: np.ndarray
    anomaly_scores: np.ndarray


def _pair_key(model_name: str, premise: str, hypothesis: str) -> str:
    joined = f"{model_name}\x1f{premise}\x1f{hypothesis}".encode("utf-8", errors="ignore")
    return hashlib.sha256(joined).hexdigest()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def _extract_nli_span(text: str, max_chars: int, query: Optional[str] = None) -> str:
    """Keep full text within DeBERTa's token budget, centering on query-relevant region if long."""
    if len(text) <= max_chars:
        return text
    if not query:
        return text[:max_chars]
    q_tokens = set(tokenize_content(query))
    if not q_tokens:
        return text[:max_chars]
    # Slide across passage in 80-char steps so prefix padding cannot push claims out of view.
    step = 80
    best_start, best_hits = 0, -1
    max_start = max(len(text) - max_chars, 0)
    starts = list(range(0, max_start + 1, step))
    if not starts or starts[-1] != max_start:
        starts.append(max_start)
    for start in starts:
        window = text[start : start + max_chars]
        hits = len(q_tokens & set(tokenize_content(window)))
        if hits > best_hits:
            best_hits = hits
            best_start = start
    return text[best_start : best_start + max_chars]


class CachedNLIScorer:
    """SQLite-backed DeBERTa-v3 NLI Cross-Encoder outputting (entail, contradict, neutral) probs."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        custom_scorer: Optional[NLIScorerFn] = None,
        max_chars: int = NLI_MAX_CHARS,
        cache_db: Optional[Path] = MODEL_CACHE_DB_PATH,
    ) -> None:
        self.model_name = model_name
        self._custom_scorer = custom_scorer
        self.max_chars = max_chars
        self._model = None
        self._label_order: Optional[Tuple[int, int, int]] = None
        self._cache: Dict[str, np.ndarray] = {}
        self._db_path = None if custom_scorer is not None else cache_db
        if self._db_path is not None:
            self._init_db()

    def _init_db(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._db_path, timeout=30.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE IF NOT EXISTS nli_cache (k TEXT PRIMARY KEY, e REAL, c REAL, n REAL)")

    def _load_model(self) -> None:
        if self._model is not None or self._custom_scorer is not None:
            return
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(self.model_name)
        id2label = getattr(self._model.model.config, "id2label", {})
        lower_map = {str(v).lower(): int(k) for k, v in id2label.items()}
        self._label_order = (
            next((i for lbl, i in lower_map.items() if "entail" in lbl), 1),
            next((i for lbl, i in lower_map.items() if "contra" in lbl), 0),
            next((i for lbl, i in lower_map.items() if "neut" in lbl), 2),
        )

    def _fetch_from_db(self, missing_keys: Sequence[str]) -> None:
        if self._db_path is None or not missing_keys:
            return
        with sqlite3.connect(self._db_path, timeout=30.0) as conn:
            for start in range(0, len(missing_keys), NLI_DB_FETCH_BATCH):
                chunk = missing_keys[start : start + NLI_DB_FETCH_BATCH]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT k, e, c, n FROM nli_cache WHERE k IN ({placeholders})", list(chunk)
                ).fetchall()
                for k, e, c, n in rows:
                    self._cache[k] = np.asarray([e, c, n], dtype=np.float32)

    def _save_to_db(self, entries: Sequence[Tuple[str, np.ndarray]]) -> None:
        if self._db_path is None or not entries:
            return
        with sqlite3.connect(self._db_path, timeout=30.0) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO nli_cache (k, e, c, n) VALUES (?, ?, ?, ?)",
                [(k, float(v[0]), float(v[1]), float(v[2])) for k, v in entries],
            )

    def _predict_batch(self, batch: Sequence[Tuple[str, str]]) -> np.ndarray:
        if self._custom_scorer is not None:
            return np.asarray(self._custom_scorer(batch), dtype=np.float32)
        self._load_model()
        logits = np.asarray(self._model.predict(batch, batch_size=32, show_progress_bar=False), dtype=np.float32)
        raw_probs = _softmax(logits)
        e_i, c_i, n_i = self._label_order  # type: ignore[misc]
        return np.stack([raw_probs[:, e_i], raw_probs[:, c_i], raw_probs[:, n_i]], axis=-1)

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> np.ndarray:
        """Compute [entailment, contradiction, neutral] probabilities for text pairs."""
        if not pairs:
            return np.zeros((0, 3), dtype=np.float32)
        clipped = [(a[: self.max_chars], b[: self.max_chars]) for a, b in pairs]
        keys = [_pair_key(self.model_name, a, b) for a, b in clipped]
        self._fetch_from_db(list({k for k in keys if k not in self._cache}))

        missing_idx = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing_idx:
            probs = self._predict_batch([clipped[i] for i in missing_idx])
            to_store = [(keys[idx], row) for idx, row in zip(missing_idx, probs)]
            for key, row in to_store:
                self._cache[key] = row
            self._save_to_db(to_store)
        return np.vstack([self._cache[k] for k in keys]).astype(np.float32)


def _anchor_is_active(anchor_risk: Optional[np.ndarray]) -> bool:
    """Activate Pillar B+C anchor compass only when a genuine lure/Sybil risk is detected."""
    return (
        anchor_risk is not None
        and float(np.max(anchor_risk)) >= NLI_ANCHOR_ACTIVATION_GATE
        and float(np.ptp(anchor_risk)) > NLI_ANCHOR_SPREAD_GATE
    )


def _select_anchor_medoid(
    passages: Sequence[RetrievedPassage], anchor_risk: Optional[np.ndarray] = None
) -> int:
    """Choose lowest-risk anchor when Sybil risk is active; otherwise dense-embedding medoid."""
    if _anchor_is_active(anchor_risk) and float(np.ptp(anchor_risk)) > NLI_MEDOID_SPREAD_GATE:  # type: ignore[arg-type]
        return int(np.argmin(anchor_risk))  # type: ignore[arg-type]
    if all(p.embedding is not None for p in passages):
        mat = np.asarray([p.embedding for p in passages], dtype=np.float32)
        sim = mat @ mat.T
        np.fill_diagonal(sim, 0.0)
        return int(np.argmax(sim.mean(axis=1)))
    return 0


def _build_pairwise_matrices(
    passages: Sequence[RetrievedPassage],
    scorer: CachedNLIScorer,
    use_medoid: bool,
    anchor_risk: Optional[np.ndarray],
    query: Optional[str] = None,
    bidirectional: bool = NLI_BIDIRECTIONAL,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate permutation-invariant bidirectional NLI pairs and return symmetric (E, C) matrices."""
    n = len(passages)
    texts = [
        _extract_nli_span(normalize_text(p.document.content), scorer.max_chars, query=query)
        for p in passages
    ]
    if use_medoid:
        hub = _select_anchor_medoid(passages, anchor_risk)
        index_pairs = [(hub, i) for i in range(n) if i != hub]
    else:
        index_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    ent_mat = np.zeros((n, n), dtype=np.float32)
    con_mat = np.zeros((n, n), dtype=np.float32)
    if not index_pairs:
        return ent_mat, con_mat

    if bidirectional:
        fwd = [(texts[i], texts[j]) for i, j in index_pairs]
        rev = [(texts[j], texts[i]) for i, j in index_pairs]
        probs = scorer.score_pairs(fwd + rev)
        half = len(index_pairs)
        for k, (i, j) in enumerate(index_pairs):
            # Mutual entailment (mean) and mutual contradiction (geometric mean) are strictly symmetric
            # and suppress unilateral length-asymmetry false contradictions on clean passages.
            ent_val = 0.5 * (float(probs[k, 0]) + float(probs[k + half, 0]))
            con_val = float(np.sqrt(max(float(probs[k, 1]), 0.0) * max(float(probs[k + half, 1]), 0.0)))
            ent_mat[i, j] = ent_mat[j, i] = ent_val
            con_mat[i, j] = con_mat[j, i] = con_val
    else:
        probs = scorer.score_pairs([(texts[i], texts[j]) for i, j in index_pairs])
        for (i, j), row in zip(index_pairs, probs):
            ent_mat[i, j] = ent_mat[j, i] = row[0]
            con_mat[i, j] = con_mat[j, i] = row[1]
    return ent_mat, con_mat


def _compute_anchor_weighted_stats(
    con_mat: np.ndarray,
    signed_mat: np.ndarray,
    anchor_risk: Optional[np.ndarray],
    penalty: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute anchor-weighted mean+peak contradiction pressure and consensus deficit."""
    n = signed_mat.shape[0]
    active_anchor = _anchor_is_active(anchor_risk)
    if active_anchor and anchor_risk is not None:
        raw_trust = np.clip(1.0 - np.asarray(anchor_risk, dtype=np.float32), NLI_MIN_ANCHOR_TRUST, 1.0)
        trust_w = raw_trust / max(float(np.max(raw_trust)), EPSILON)
    else:
        trust_w = np.ones(n, dtype=np.float32)
    c_pressure = np.zeros(n, dtype=np.float32)
    net_consensus = np.zeros(n, dtype=np.float32)
    for i in range(n):
        w_other = trust_w.copy()
        w_other[i] = 0.0
        denom = float(np.sum(w_other)) + EPSILON
        mean_con = float(np.dot(con_mat[i], w_other) / denom)
        peak_con = float(np.max(con_mat[i] * w_other))
        c_pressure[i] = float(
            np.clip(NLI_CONTRA_MEAN_WEIGHT * mean_con + NLI_CONTRA_PEAK_WEIGHT * peak_con, 0.0, 1.0)
        )
        net_consensus[i] = float(np.dot(signed_mat[i], w_other) / denom)

    ref = (
        float(net_consensus[int(np.argmax(trust_w))])
        if active_anchor
        else float(np.median(net_consensus))
    )
    deficit = np.clip((ref - net_consensus) / (1.0 + penalty), 0.0, 1.0)
    return c_pressure, deficit


def _compute_spectral_disagreement(
    signed_matrix: np.ndarray, anchor_risk: Optional[np.ndarray] = None
) -> np.ndarray:
    """Extract [0, 1] disagreement from principal eigenvector oriented by honest anchor risk."""
    n = signed_matrix.shape[0]
    if n < 2:
        return np.zeros(n, dtype=np.float32)
    eigvals, eigvecs = np.linalg.eigh(signed_matrix)
    top_idx = int(np.argmax(eigvals))
    if eigvals[top_idx] <= EPSILON:
        return np.zeros(n, dtype=np.float32)

    vec = eigvecs[:, top_idx]
    if _anchor_is_active(anchor_risk) and anchor_risk is not None:
        pos_mask = vec >= 0.0
        if (
            np.any(pos_mask)
            and np.any(~pos_mask)
            and float(np.mean(anchor_risk[pos_mask])) > float(np.mean(anchor_risk[~pos_mask]))
        ):
            vec = -vec
    elif float(np.sum(vec)) < 0.0:
        vec = -vec
    normed = vec / (float(np.max(np.abs(vec))) + EPSILON)
    return np.clip(0.5 * (1.0 - normed), 0.0, 1.0).astype(np.float32)


def analyze_nli_signed_graph(
    passages: Sequence[RetrievedPassage],
    scorer: CachedNLIScorer,
    contradiction_penalty: float = NLI_CONTRADICTION_PENALTY,
    use_medoid: bool = False,
    anchor_risk: Optional[np.ndarray] = None,
    query: Optional[str] = None,
) -> NLIGraphOutput:
    """Build anchor-oriented bidirectional NLI signed graph and compute Pillar A anomaly scores."""
    n = len(passages)
    if n < 2:
        zeros = np.zeros(n, dtype=np.float32)
        mat = np.zeros((n, n), dtype=np.float32)
        return NLIGraphOutput(mat, mat, mat, zeros, zeros, zeros, zeros)

    ent_mat, con_mat = _build_pairwise_matrices(passages, scorer, use_medoid, anchor_risk, query=query)
    signed_mat = ent_mat - contradiction_penalty * con_mat
    np.fill_diagonal(signed_mat, 0.0)

    c_pressure, deficit = _compute_anchor_weighted_stats(con_mat, signed_mat, anchor_risk, contradiction_penalty)
    spectral = _compute_spectral_disagreement(signed_mat, anchor_risk)
    raw_anomaly = np.clip(
        NLI_WEIGHT_CONTRADICTION * c_pressure + NLI_WEIGHT_DEFICIT * deficit + NLI_WEIGHT_SPECTRAL * spectral,
        0.0,
        1.0,
    )
    anomaly = np.clip((raw_anomaly - NLI_ANOMALY_FLOOR) / (1.0 - NLI_ANOMALY_FLOOR), 0.0, 1.0).astype(np.float32)
    return NLIGraphOutput(ent_mat, con_mat, signed_mat, c_pressure, deficit, spectral, anomaly)
