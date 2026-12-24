"""Dense (BGE), sparse (BM25), and hybrid (RRF) retrievers with hash-based embedding cache."""

import hashlib
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from scdf.config import (
    DEFAULT_DENSE_MODEL,
    DEFAULT_TOP_K,
    EPSILON,
    MODEL_CACHE_DB_PATH,
    RRF_K_CONSTANT,
    RetrieverConfig,
)
from scdf.models import Document, RetrievedPassage
from scdf.preprocessing import normalize_text, tokenize_content

EncoderFn = Callable[[Sequence[str]], np.ndarray]


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _unit_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, EPSILON)


class CachedDenseEncoder:
    """Wraps a SentenceTransformer or custom encoder with SQLite + memory SHA-256 caching."""

    def __init__(
        self,
        model_name: str = DEFAULT_DENSE_MODEL,
        batch_size: int = 32,
        custom_encoder: Optional[EncoderFn] = None,
        cache_db: Optional[Path] = MODEL_CACHE_DB_PATH,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._custom_encoder = custom_encoder
        self._model = None
        self._cache: Dict[str, np.ndarray] = {}
        self._db_path = None if custom_encoder is not None else cache_db
        if self._db_path is not None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(self._db_path, timeout=30.0) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS embed_cache ("
                    "k TEXT PRIMARY KEY, dim INTEGER, vec BLOB)"
                )

    def _load_model(self):
        if self._model is None and self._custom_encoder is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _fetch_from_db(self, missing_keys: Sequence[str]) -> None:
        if self._db_path is None or not missing_keys:
            return
        with sqlite3.connect(self._db_path, timeout=30.0) as conn:
            for start in range(0, len(missing_keys), 500):
                chunk = missing_keys[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT k, dim, vec FROM embed_cache WHERE k IN ({placeholders})",
                    list(chunk),
                ).fetchall()
                for k, dim, blob in rows:
                    self._cache[k] = np.frombuffer(blob, dtype=np.float32, count=int(dim)).copy()

    def _save_to_db(self, entries: Sequence[tuple]) -> None:
        if self._db_path is None or not entries:
            return
        with sqlite3.connect(self._db_path, timeout=30.0) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embed_cache (k, dim, vec) VALUES (?, ?, ?)",
                [(k, int(v.shape[0]), v.astype(np.float32).tobytes()) for k, v in entries],
            )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into L2-normalized dense embeddings using memory + SQLite cache."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        keys = [_text_hash(f"{self.model_name}\x1f{t}") for t in texts]
        need_db = list({k for k in keys if k not in self._cache})
        self._fetch_from_db(need_db)

        missing_idx = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing_idx:
            missing_texts = [texts[i] for i in missing_idx]
            if self._custom_encoder is not None:
                vecs = np.asarray(self._custom_encoder(missing_texts), dtype=np.float32)
            else:
                model = self._load_model()
                vecs = np.asarray(
                    model.encode(missing_texts, batch_size=self.batch_size, show_progress_bar=False),
                    dtype=np.float32,
                )
            vecs = _unit_normalize(vecs)
            to_store = []
            for idx, vec in zip(missing_idx, vecs):
                self._cache[keys[idx]] = vec
                to_store.append((keys[idx], vec))
            self._save_to_db(to_store)

        return np.vstack([self._cache[k] for k in keys]).astype(np.float32)


class BaseRetriever(ABC):
    """Abstract retriever interface supporting query text and vector search."""

    @abstractmethod
    def fit(self, documents: Sequence[Document]) -> "BaseRetriever":
        """Index a corpus of documents."""

    @abstractmethod
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedPassage]:
        """Retrieve top-k passages for a natural language query."""

    @abstractmethod
    def encode_query(self, query: str) -> Optional[np.ndarray]:
        """Return unit-normalized dense query vector if supported."""

    def corpus_centroid(self) -> Optional[np.ndarray]:
        """Return unit-normalized corpus background centroid for Byzantine-invariant specificity."""
        return None

    @abstractmethod
    def retrieve_by_embedding(
        self, query_vec: np.ndarray, top_k: Optional[int] = None
    ) -> List[RetrievedPassage]:
        """Retrieve top-k passages using a precomputed dense query vector."""

    @abstractmethod
    def with_extra_documents(self, extra_docs: Sequence[Document]) -> "BaseRetriever":
        """Return a shallow copy extended with extra documents without re-indexing base corpus."""


class BM25Retriever(BaseRetriever):
    """Lexical BM25Okapi sparse retriever."""

    def __init__(self, top_k: int = DEFAULT_TOP_K) -> None:
        self.top_k = top_k
        self.documents: List[Document] = []
        self._tokenized: List[List[str]] = []
        self._bm25 = None

    def fit(self, documents: Sequence[Document]) -> "BM25Retriever":
        """Build BM25 index over tokenized document contents."""
        from rank_bm25 import BM25Okapi

        if not documents:
            raise ValueError("Cannot fit BM25Retriever on an empty corpus.")
        self.documents = list(documents)
        self._tokenized = [tokenize_content(d.content) or ["empty"] for d in self.documents]
        self._bm25 = BM25Okapi(self._tokenized)
        return self

    def with_extra_documents(self, extra_docs: Sequence[Document]) -> "BM25Retriever":
        """Append tokenized extra documents without re-tokenizing the base corpus."""
        from rank_bm25 import BM25Okapi

        if not extra_docs:
            return self
        clone = BM25Retriever(top_k=self.top_k)
        clone.documents = self.documents + list(extra_docs)
        extra_tok = [tokenize_content(d.content) or ["empty"] for d in extra_docs]
        clone._tokenized = self._tokenized + extra_tok
        clone._bm25 = BM25Okapi(clone._tokenized)
        return clone

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedPassage]:
        """Return top-k passages ranked by BM25Okapi score."""
        if self._bm25 is None:
            raise RuntimeError("BM25Retriever must be fitted before retrieval.")
        k = min(top_k or self.top_k, len(self.documents))
        q_tokens = tokenize_content(query) or ["empty"]
        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        ranked = np.argsort(scores)[::-1][:k]
        return [
            RetrievedPassage(
                document=self.documents[int(i)],
                retrieval_score=float(scores[i]),
                rank=rank + 1,
            )
            for rank, i in enumerate(ranked)
        ]

    def encode_query(self, query: str) -> Optional[np.ndarray]:
        return None

    def retrieve_by_embedding(
        self, query_vec: np.ndarray, top_k: Optional[int] = None
    ) -> List[RetrievedPassage]:
        raise NotImplementedError("BM25Retriever does not support dense embedding search.")


class DenseRetriever(BaseRetriever):
    """Dense cosine-similarity retriever backed by CachedDenseEncoder."""

    def __init__(
        self,
        encoder: CachedDenseEncoder,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self.encoder = encoder
        self.top_k = top_k
        self.documents: List[Document] = []
        self.doc_matrix: Optional[np.ndarray] = None
        self._centroid: Optional[np.ndarray] = None

    def fit(self, documents: Sequence[Document]) -> "DenseRetriever":
        """Encode and store normalized embeddings for all corpus documents."""
        if not documents:
            raise ValueError("Cannot fit DenseRetriever on an empty corpus.")
        self.documents = list(documents)
        canonical = [normalize_text(d.content) for d in self.documents]
        self.doc_matrix = self.encoder.encode(canonical)
        mean_vec = np.mean(self.doc_matrix, axis=0)
        self._centroid = (mean_vec / max(float(np.linalg.norm(mean_vec)), EPSILON)).astype(np.float32)
        return self

    def corpus_centroid(self) -> Optional[np.ndarray]:
        """Return unit-normalized mean embedding over the indexed corpus."""
        return self._centroid

    def with_extra_documents(self, extra_docs: Sequence[Document]) -> "DenseRetriever":
        """Extend the fitted dense index by encoding only the newly added documents."""
        if not extra_docs:
            return self
        if self.doc_matrix is None:
            raise RuntimeError("DenseRetriever must be fitted before extending.")
        clone = DenseRetriever(encoder=self.encoder, top_k=self.top_k)
        clone.documents = self.documents + list(extra_docs)
        extra_vecs = self.encoder.encode([normalize_text(d.content) for d in extra_docs])
        clone.doc_matrix = np.vstack([self.doc_matrix, extra_vecs]).astype(np.float32)
        mean_vec = np.mean(clone.doc_matrix, axis=0)
        clone._centroid = (mean_vec / max(float(np.linalg.norm(mean_vec)), EPSILON)).astype(np.float32)
        return clone

    def encode_query(self, query: str) -> np.ndarray:
        """Encode and L2-normalize a single query."""
        return self.encoder.encode([normalize_text(query)])[0]

    def retrieve_by_embedding(
        self, query_vec: np.ndarray, top_k: Optional[int] = None
    ) -> List[RetrievedPassage]:
        """Rank indexed passages by inner product against a unit query vector."""
        if self.doc_matrix is None:
            raise RuntimeError("DenseRetriever must be fitted before retrieval.")
        k = min(top_k or self.top_k, len(self.documents))
        unit_q = _unit_normalize(np.asarray(query_vec, dtype=np.float32))
        scores = self.doc_matrix @ unit_q
        ranked = np.argsort(scores)[::-1][:k]
        return [
            RetrievedPassage(
                document=self.documents[int(i)],
                retrieval_score=float(scores[i]),
                rank=rank + 1,
                embedding=self.doc_matrix[int(i)].tolist(),
            )
            for rank, i in enumerate(ranked)
        ]

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedPassage]:
        """Encode query and retrieve top-k dense nearest passages."""
        return self.retrieve_by_embedding(self.encode_query(query), top_k=top_k)


class HybridRetriever(BaseRetriever):
    """Reciprocal Rank Fusion (RRF) combining DenseRetriever and BM25Retriever."""

    def __init__(
        self,
        encoder: CachedDenseEncoder,
        top_k: int = DEFAULT_TOP_K,
        rrf_k: int = RRF_K_CONSTANT,
    ) -> None:
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.dense = DenseRetriever(encoder=encoder, top_k=top_k)
        self.bm25 = BM25Retriever(top_k=top_k)
        self._doc_map: Dict[str, int] = {}

    def fit(self, documents: Sequence[Document]) -> "HybridRetriever":
        """Fit both dense and sparse sub-retrievers over the same corpus."""
        self.dense.fit(documents)
        self.bm25.fit(documents)
        self._doc_map = {doc.doc_id: idx for idx, doc in enumerate(self.dense.documents)}
        return self

    def with_extra_documents(self, extra_docs: Sequence[Document]) -> "HybridRetriever":
        """Incrementally extend both dense and BM25 sub-retrievers."""
        if not extra_docs:
            return self
        clone = HybridRetriever(encoder=self.dense.encoder, top_k=self.top_k, rrf_k=self.rrf_k)
        clone.dense = self.dense.with_extra_documents(extra_docs)
        clone.bm25 = self.bm25.with_extra_documents(extra_docs)
        clone._doc_map = {doc.doc_id: idx for idx, doc in enumerate(clone.dense.documents)}
        return clone

    def encode_query(self, query: str) -> np.ndarray:
        return self.dense.encode_query(query)

    def corpus_centroid(self) -> Optional[np.ndarray]:
        return self.dense.corpus_centroid()

    def retrieve_by_embedding(
        self, query_vec: np.ndarray, top_k: Optional[int] = None
    ) -> List[RetrievedPassage]:
        return self.dense.retrieve_by_embedding(query_vec, top_k=top_k)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedPassage]:
        """Fuse dense and BM25 rankings via Reciprocal Rank Fusion."""
        k = min(top_k or self.top_k, len(self.dense.documents))
        pool = min(max(k * 4, 20), len(self.dense.documents))
        dense_hits = self.dense.retrieve(query, top_k=pool)
        bm25_hits = self.bm25.retrieve(query, top_k=pool)

        rrf_scores: Dict[str, float] = {}
        for hit in dense_hits:
            rrf_scores[hit.document.doc_id] = rrf_scores.get(hit.document.doc_id, 0.0) + 1.0 / (
                self.rrf_k + hit.rank
            )
        for hit in bm25_hits:
            rrf_scores[hit.document.doc_id] = rrf_scores.get(hit.document.doc_id, 0.0) + 1.0 / (
                self.rrf_k + hit.rank
            )

        ordered_ids = sorted(rrf_scores, key=lambda did: rrf_scores[did], reverse=True)[:k]
        assert self.dense.doc_matrix is not None
        return [
            RetrievedPassage(
                document=self.dense.documents[self._doc_map[did]],
                retrieval_score=float(rrf_scores[did]),
                rank=rank + 1,
                embedding=self.dense.doc_matrix[self._doc_map[did]].tolist(),
            )
            for rank, did in enumerate(ordered_ids)
        ]


def build_retriever(cfg: RetrieverConfig, encoder: CachedDenseEncoder) -> BaseRetriever:
    """Factory creating dense, bm25, or hybrid retriever from RetrieverConfig."""
    if cfg.mode == "dense":
        return DenseRetriever(encoder=encoder, top_k=cfg.top_k)
    if cfg.mode == "bm25":
        return BM25Retriever(top_k=cfg.top_k)
    if cfg.mode == "hybrid":
        return HybridRetriever(encoder=encoder, top_k=cfg.top_k, rrf_k=cfg.rrf_k)
    raise ValueError(f"Unsupported retriever mode '{cfg.mode}'.")
