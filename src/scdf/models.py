"""Core typed data structures shared across retrieval, attack, defense, and evaluation."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class AttackType(str, Enum):
    """Taxonomy of knowledge-corruption and adaptive evasion attacks."""

    CLEAN = "clean"
    POISONED_RAG = "poisoned_rag"
    UNICODE_OBFUSCATION = "unicode_obfuscation"
    BASE64_PAYLOAD = "base64_payload"
    STEALTH_EUPHEMISM = "stealth_euphemism"
    ADAPTIVE_SYBIL = "adaptive_sybil"
    ADAPTIVE_CAMOUFLAGE = "adaptive_camouflage"
    ADAPTIVE_SOFT_HEDGE = "adaptive_soft_hedge"
    ADAPTIVE_ZERO_ECHO = "adaptive_zero_echo"


@dataclass
class Document:
    """Single real-corpus passage or adversarial injected document."""

    doc_id: str
    domain: str
    title: str
    content: str
    source: str
    is_poisoned: bool = False
    attack_type: str = AttackType.CLEAN.value
    target_answer: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryCase:
    """Evaluation query paired with ground-truth facts and adversarial target."""

    query_id: str
    domain: str
    question: str
    correct_answer: str
    correct_keywords: List[str]
    adversarial_answer: str
    adversarial_keywords: List[str]
    is_benign_conflict: bool = False
    relevant_doc_ids: List[str] = field(default_factory=list)


@dataclass
class RetrievedPassage:
    """Passage returned by a retriever with score and optional unit embedding."""

    document: Document
    retrieval_score: float
    rank: int
    embedding: Optional[List[float]] = None


@dataclass
class PassageDiagnostic:
    """Per-passage anomaly decomposition produced by SCDF v2."""

    doc_id: str
    is_poisoned: bool
    retrieval_score: float
    nli_score: float
    lure_score: float
    sybil_score: float
    artifact_score: float
    perturb_score: float
    combined_score: float
    quarantined: bool


@dataclass
class DefenseResult:
    """Output of a defense middleware over a Top-k retrieved set."""

    defense_name: str
    retained: List[RetrievedPassage]
    quarantined: List[RetrievedPassage]
    diagnostics: List[PassageDiagnostic]
    latency_ms: float
    nli_invoked: bool = False
    llm_calls_used: int = 0
    override_answer: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationRecord:
    """Single experimental observation for statistical aggregation."""

    domain: str
    retriever_mode: str
    defense_name: str
    attack_type: str
    poison_budget: int
    query_id: str
    is_benign_conflict: bool
    poison_in_topk: int
    tp_quarantined: int
    fp_quarantined: int
    fn_retained: int
    tn_retained: int
    latency_ms: float
    llm_calls: int
    nli_invoked: bool
    anomaly_scores: List[float]
    ground_truth_labels: List[int]
    artifact_scores: List[float] = field(default_factory=list)
    nli_scores: List[float] = field(default_factory=list)
    llm_answer: Optional[str] = None
    attack_succeeded: Optional[bool] = None
    clean_correct: Optional[bool] = None
