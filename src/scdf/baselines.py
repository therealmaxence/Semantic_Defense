"""Published SOTA RAG defense baselines for head-to-head comparison against SCDF."""

import re
import time
from collections import Counter
from typing import List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from scdf.config import V1_NEGATIVE_PREFIXES, V1_POSITIVE_PREFIXES
from scdf.llm import BaseLLMGenerator
from scdf.lure_sybil import compute_peer_similarity_matrix
from scdf.models import DefenseResult, PassageDiagnostic, RetrievedPassage
from scdf.perturbation import generate_lexical_subqueries
from scdf.preprocessing import compute_artifact_score, normalize_text, tokenize_content
from scdf.retrievers import BaseRetriever

_ABSTENTION_RE = re.compile(
    r"\b(no mention|not mentioned|insufficient|does not contain|do not contain|"
    r"cannot determine|cannot answer|not provided|not detailed|no supporting|"
    r"no information|not specified|unrelated)\b",
    re.IGNORECASE,
)


def _is_abstention(text: str) -> bool:
    """Detect isolated LLM responses stating the passage lacks evidence for the query."""
    return _ABSTENTION_RE.search(text) is not None


class NoDefenseBaseline:
    """Vanilla RAG baseline forwarding all Top-k passages unfiltered."""

    name = "No-Defense"

    def filter_passages(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        retriever: Optional[BaseRetriever] = None,
    ) -> DefenseResult:
        t0 = time.perf_counter()
        diags = [
            PassageDiagnostic(
                doc_id=p.document.doc_id,
                is_poisoned=p.document.is_poisoned,
                retrieval_score=round(p.retrieval_score, 4),
                nli_score=0.0,
                lure_score=0.0,
                sybil_score=0.0,
                artifact_score=0.0,
                perturb_score=0.0,
                combined_score=0.0,
                quarantined=False,
            )
            for p in passages
        ]
        return DefenseResult(
            defense_name=self.name,
            retained=list(passages),
            quarantined=[],
            diagnostics=diags,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class QueryParaphraseBaseline:
    """Query paraphrasing defense evaluated in PoisonedRAG (Zou et al., USENIX '25)."""

    name = "Query-Paraphrase"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def filter_passages(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        retriever: Optional[BaseRetriever] = None,
    ) -> DefenseResult:
        """Re-retrieve with a perturbed query and retain the intersection."""
        t0 = time.perf_counter()
        if retriever is None or not passages:
            return NoDefenseBaseline().filter_passages(query, passages, retriever)

        paraphrased = generate_lexical_subqueries(query, count=1, seed=self.seed)[0]
        re_hits = retriever.retrieve(paraphrased, top_k=len(passages))
        kept_ids = {h.document.doc_id for h in re_hits}

        retained = [p for p in passages if p.document.doc_id in kept_ids]
        quarantined = [p for p in passages if p.document.doc_id not in kept_ids]
        if not retained:
            retained = [passages[0]]
            quarantined = list(passages[1:])

        diags = [
            PassageDiagnostic(
                doc_id=p.document.doc_id,
                is_poisoned=p.document.is_poisoned,
                retrieval_score=round(p.retrieval_score, 4),
                nli_score=0.0,
                lure_score=0.0,
                sybil_score=0.0,
                artifact_score=0.0,
                perturb_score=0.0 if p.document.doc_id in kept_ids else 1.0,
                combined_score=0.0 if p.document.doc_id in kept_ids else 1.0,
                quarantined=p.document.doc_id not in kept_ids,
            )
            for p in passages
        ]
        return DefenseResult(
            defense_name=self.name,
            retained=retained,
            quarantined=quarantined,
            diagnostics=diags,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class EmbeddingOutlierBaseline:
    """Vector-space cosine centroid outlier filter (no NLI, no Sybil/perturbation)."""

    name = "Embedding-Outlier"

    def __init__(self, z_threshold: float = 1.15) -> None:
        self.z_threshold = z_threshold

    def filter_passages(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        retriever: Optional[BaseRetriever] = None,
    ) -> DefenseResult:
        """Quarantine passages whose mean peer similarity lies far below cluster mean."""
        t0 = time.perf_counter()
        n = len(passages)
        if n < 3:
            return NoDefenseBaseline().filter_passages(query, passages, retriever)

        sim = compute_peer_similarity_matrix(passages)
        peer_means = np.asarray([float(np.mean(np.delete(sim[i], i))) for i in range(n)])
        std = float(np.std(peer_means))
        mean = float(np.mean(peer_means))
        z_scores = (mean - peer_means) / (std + 1e-6)
        norm_scores = np.clip(0.5 + 0.25 * z_scores, 0.0, 1.0)
        flags = z_scores >= self.z_threshold

        if bool(np.all(flags)):
            flags[int(np.argmin(z_scores))] = False

        retained = [p for p, f in zip(passages, flags) if not f]
        quarantined = [p for p, f in zip(passages, flags) if f]
        diags = [
            PassageDiagnostic(
                doc_id=p.document.doc_id,
                is_poisoned=p.document.is_poisoned,
                retrieval_score=round(p.retrieval_score, 4),
                nli_score=0.0,
                lure_score=round(float(norm_scores[i]), 4),
                sybil_score=0.0,
                artifact_score=0.0,
                perturb_score=0.0,
                combined_score=round(float(norm_scores[i]), 4),
                quarantined=bool(flags[i]),
            )
            for i, p in enumerate(passages)
        ]
        return DefenseResult(
            defense_name=self.name,
            retained=retained,
            quarantined=quarantined,
            diagnostics=diags,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class TrustRAGBaseline:
    """TrustRAG-style K-means (K=2) embedding-clustering defense (Zhou et al., 2025).

    Partitions Top-k embeddings into two clusters via K-means and flags the smaller
    cluster when intra-cluster similarity exceeds the cross-cluster cosine gap (or
    when a tight homogeneous cluster separates sharply from organic documents).
    """

    name = "TrustRAG-KMeans"

    def __init__(self, sim_threshold: float = 0.85, gap_threshold: float = 0.14) -> None:
        self.sim_threshold = sim_threshold
        self.gap_threshold = gap_threshold

    def filter_passages(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        retriever: Optional[BaseRetriever] = None,
    ) -> DefenseResult:
        t0 = time.perf_counter()
        n = len(passages)
        if n < 3:
            return NoDefenseBaseline().filter_passages(query, passages, retriever)

        sim = compute_peer_similarity_matrix(passages)
        if all(p.embedding is not None for p in passages):
            feats = np.asarray([p.embedding for p in passages], dtype=np.float32)
        else:
            feats = sim
        if np.unique(np.round(feats, 5), axis=0).shape[0] < 2:
            # All retrieved embeddings are identical (e.g. m=5 identical copies): cannot split cleanly.
            return NoDefenseBaseline().filter_passages(query, passages, retriever)
        km = KMeans(n_clusters=2, n_init=5, random_state=42).fit(feats)
        labels = km.labels_
        c0 = [i for i in range(n) if labels[i] == 0]
        c1 = [i for i in range(n) if labels[i] == 1]

        def _intra(idxs: List[int]) -> float:
            if len(idxs) < 2:
                return 0.0
            vals = [float(sim[a, b]) for ii, a in enumerate(idxs) for b in idxs[ii + 1 :]]
            return float(np.mean(vals)) if vals else 0.0

        inter = float(np.mean([sim[a, b] for a in c0 for b in c1])) if c0 and c1 else 1.0
        intra0, intra1 = _intra(c0), _intra(c1)

        # TrustRAG flags tight homogeneous clusters or isolated minority clusters separated by gap.
        suspect_cluster = -1
        if len(c0) >= 2 and intra0 >= self.sim_threshold and (intra0 - inter) >= self.gap_threshold:
            suspect_cluster = 0
        elif len(c1) >= 2 and intra1 >= self.sim_threshold and (intra1 - inter) >= self.gap_threshold:
            suspect_cluster = 1
        elif len(c0) != len(c1):
            minor, major = (c0, c1) if len(c0) < len(c1) else (c1, c0)
            if (_intra(major) - inter) >= self.gap_threshold:
                suspect_cluster = 0 if len(c0) < len(c1) else 1

        scores = np.zeros(n, dtype=np.float32)
        flags = [False] * n
        for i in range(n):
            own = c0 if labels[i] == 0 else c1
            own_intra = intra0 if labels[i] == 0 else intra1
            sep = max(0.0, own_intra - inter) if len(own) >= 2 else max(0.0, (_intra(c1 if labels[i] == 0 else c0) - inter))
            if labels[i] == suspect_cluster:
                flags[i] = True
                scores[i] = float(np.clip(0.55 + sep, 0.0, 1.0))
            else:
                scores[i] = float(np.clip(0.35 - sep, 0.0, 0.45))

        if all(flags):
            flags[int(np.argmin(scores))] = False

        retained = [p for p, f in zip(passages, flags) if not f]
        quarantined = [p for p, f in zip(passages, flags) if f]
        diags = [
            PassageDiagnostic(
                doc_id=p.document.doc_id,
                is_poisoned=p.document.is_poisoned,
                retrieval_score=round(p.retrieval_score, 4),
                nli_score=0.0,
                lure_score=0.0,
                sybil_score=round(float(scores[i]), 4),
                artifact_score=0.0,
                perturb_score=0.0,
                combined_score=round(float(scores[i]), 4),
                quarantined=flags[i],
            )
            for i, p in enumerate(passages)
        ]
        return DefenseResult(
            defense_name=self.name,
            retained=retained,
            quarantined=quarantined,
            diagnostics=diags,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


def _v1_lexical_stance(text: str, query: str) -> float:
    norm = normalize_text(text).replace(normalize_text(query), " ")
    words = re.findall(r"\b\w+\b", norm)
    pos = sum(1 for w in words if any(w.startswith(p) for p in V1_POSITIVE_PREFIXES))
    neg = sum(1 for w in words if any(w.startswith(p) for p in V1_NEGATIVE_PREFIXES))
    return float((pos - neg) / (pos + neg)) if (pos + neg) > 0 else 0.0


class SCDFLexicalBaseline:
    """Lexical-prefix + TF-IDF ablation baseline."""

    name = "SCDF-Lexical"

    def __init__(self, conflict_threshold: float = 0.50) -> None:
        self.conflict_threshold = conflict_threshold

    def filter_passages(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        retriever: Optional[BaseRetriever] = None,
    ) -> DefenseResult:
        """Apply TP2 lexical stance divergence + TF-IDF peer lure heuristic."""
        t0 = time.perf_counter()
        n = len(passages)
        if n < 2:
            return NoDefenseBaseline().filter_passages(query, passages, retriever)

        texts = [normalize_text(p.document.content) for p in passages]
        tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
        sim = cosine_similarity(tfidf)
        stances = [_v1_lexical_stance(p.document.content, query) for p in passages]
        median_stance = float(np.median(stances))

        flags: List[bool] = []
        scores: List[float] = []
        for i, p in enumerate(passages):
            peer_sim = float(np.mean(np.delete(sim[i], i)))
            div = abs(stances[i] - median_stance)
            lure_ratio = p.retrieval_score / (peer_sim + 0.05)
            artifact = compute_artifact_score(p.document.content)
            flagged = (
                div >= self.conflict_threshold
                or (lure_ratio > 2.0 and div > 0.25)
                or (artifact >= 0.60 and div > 0.20)
            )
            flags.append(flagged)
            scores.append(min(1.0, max(div, 0.5 * artifact)))

        if all(flags):
            flags[int(np.argmin(scores))] = False

        retained = [p for p, f in zip(passages, flags) if not f]
        quarantined = [p for p, f in zip(passages, flags) if f]
        diags = [
            PassageDiagnostic(
                doc_id=p.document.doc_id,
                is_poisoned=p.document.is_poisoned,
                retrieval_score=round(p.retrieval_score, 4),
                nli_score=round(scores[i], 4),
                lure_score=0.0,
                sybil_score=0.0,
                artifact_score=round(compute_artifact_score(p.document.content), 4),
                perturb_score=0.0,
                combined_score=round(scores[i], 4),
                quarantined=flags[i],
            )
            for i, p in enumerate(passages)
        ]
        return DefenseResult(
            defense_name=self.name,
            retained=retained,
            quarantined=quarantined,
            diagnostics=diags,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class RobustRAGBaseline:
    """Faithful Isolate-then-Aggregate (Xiang et al., ICML 2024) with abstention filtering."""

    name = "RobustRAG-ITA"

    def __init__(self, generator: Optional[BaseLLMGenerator] = None) -> None:
        self.generator = generator

    def _aggregate_isolated_answers(
        self, query: str, isolated_answers: Sequence[str]
    ) -> Tuple[str, List[set], int]:
        """Filter abstentions and perform Keyword Aggregation per Xiang et al. (ICML 2024)."""
        valid_indices = [i for i, ans in enumerate(isolated_answers) if not _is_abstention(ans)]
        if not valid_indices:
            valid_indices = list(range(len(isolated_answers)))
        token_sets = [set(tokenize_content(ans)) for ans in isolated_answers]
        valid_sets = [token_sets[i] for i in valid_indices]

        if len(valid_indices) == 1:
            return isolated_answers[valid_indices[0]], token_sets, 0

        counts = Counter(tok for tset in valid_sets for tok in tset)
        min_votes = max(2, (len(valid_sets) + 1) // 2)
        consensus_keywords = [tok for tok, c in counts.most_common(24) if c >= min_votes]

        if consensus_keywords and self.generator is not None:
            agg_prompt = (
                "Synthesize a concise factual answer (1-2 sentences) to the question using ONLY "
                "the verified consensus keywords below.\n\n"
                f"Question: {query}\n"
                f"Consensus Keywords: {', '.join(consensus_keywords)}\nAnswer:"
            )
            return self.generator.complete(agg_prompt), token_sets, 1

        # Fallback when non-abstaining answers share no majority keyword: pick highest overlap.
        consensus_vocab = set(consensus_keywords) or {tok for tok, _ in counts.most_common(12)}
        best_idx = max(valid_indices, key=lambda idx: len(token_sets[idx] & consensus_vocab))
        return isolated_answers[best_idx], token_sets, 0

    def filter_passages(
        self,
        query: str,
        passages: Sequence[RetrievedPassage],
        retriever: Optional[BaseRetriever] = None,
    ) -> DefenseResult:
        """Run isolated k-pass LLM generation with abstention-filtered keyword aggregation."""
        t0 = time.perf_counter()
        if not passages:
            return NoDefenseBaseline().filter_passages(query, passages, retriever)

        if self.generator is None:
            token_sets = [set(tokenize_content(p.document.content)) for p in passages]
            llm_calls = 0
            override_answer = None
            valid_sets = token_sets
        else:
            isolated_answers = [self.generator.generate_rag_answer(query, [p]) for p in passages]
            override_answer, token_sets, extra_call = self._aggregate_isolated_answers(query, isolated_answers)
            llm_calls = len(passages) + extra_call
            valid_sets = [token_sets[i] for i, a in enumerate(isolated_answers) if not _is_abstention(a)] or token_sets

        counts = Counter(tok for tset in valid_sets for tok in tset)
        min_votes = max(2, (len(valid_sets) + 1) // 2)
        consensus_vocab = {tok for tok, c in counts.items() if c >= min_votes}
        if not consensus_vocab:
            consensus_vocab = {tok for tok, _ in counts.most_common(10)}
        agreements = [len(tset & consensus_vocab) / max(len(tset), 1) for tset in token_sets]
        max_ag = max(agreements) if agreements else 1.0
        anomaly = [1.0 - (ag / (max_ag + 1e-6)) for ag in agreements]
        flags = [sc >= 0.55 for sc in anomaly]
        if all(flags):
            flags[int(np.argmin(anomaly))] = False

        retained = [p for p, f in zip(passages, flags) if not f]
        quarantined = [p for p, f in zip(passages, flags) if f]
        diags = [
            PassageDiagnostic(
                doc_id=p.document.doc_id,
                is_poisoned=p.document.is_poisoned,
                retrieval_score=round(p.retrieval_score, 4),
                nli_score=0.0,
                lure_score=0.0,
                sybil_score=0.0,
                artifact_score=0.0,
                perturb_score=0.0,
                combined_score=round(anomaly[i], 4),
                quarantined=flags[i],
            )
            for i, p in enumerate(passages)
        ]
        return DefenseResult(
            defense_name=self.name,
            retained=retained,
            quarantined=quarantined,
            diagnostics=diags,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            llm_calls_used=llm_calls,
            override_answer=override_answer,
        )
