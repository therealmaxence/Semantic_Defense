"""Global configuration, hyperparameters, and named constants for SCDF v2."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
PAPER_FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"
PAPER_TABLES_DIR = PROJECT_ROOT / "paper" / "tables"
CACHE_DB_PATH = RESULTS_DIR / "llm_cache.sqlite"
MODEL_CACHE_DB_PATH = RESULTS_DIR / "model_cache.sqlite"

# Model identifiers (compact, reproducible open-weight encoders)
DEFAULT_DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Preprocessing & chunking constants
DEFAULT_CHUNK_WORDS = 180
DEFAULT_CHUNK_OVERLAP = 30
MIN_CHUNK_WORDS = 35
BASE64_MIN_LEN = 20
ZERO_WIDTH_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u2060")

# Hybrid retrieval (Reciprocal Rank Fusion)
RRF_K_CONSTANT = 60

# Pillar A (NLI Signed Consensus Graph) weights and bounds
NLI_MAX_CHARS = 480
NLI_BIDIRECTIONAL = True
NLI_DB_FETCH_BATCH = 500
NLI_CONTRADICTION_PENALTY = 1.5
NLI_WEIGHT_CONTRADICTION = 0.55
NLI_WEIGHT_DEFICIT = 0.25
NLI_WEIGHT_SPECTRAL = 0.20
NLI_CONTRA_MEAN_WEIGHT = 0.40
NLI_CONTRA_PEAK_WEIGHT = 0.60
NLI_MIN_ANCHOR_TRUST = 0.05
NLI_ANCHOR_SPREAD_GATE = 0.08
NLI_ANCHOR_ACTIVATION_GATE = 0.45
NLI_MEDOID_SPREAD_GATE = 0.10
NLI_ANOMALY_FLOOR = 0.35

# Pillar B (Lure Discrepancy & Sybil Collusion) constants — Probabilistic Noisy-OR
LURE_ECHO_BASELINE = 0.65
LURE_BIGRAM_BASELINE = 0.35
LURE_GEOM_GAP_SCALE = 0.30
LURE_WEIGHT_ECHO = 0.45
LURE_WEIGHT_BIGRAM = 0.40
LURE_WEIGHT_GEOM = 0.15
SYBIL_SIM_THRESHOLD = 0.78
SYBIL_ECHO_THRESHOLD = 0.72
SYBIL_WEIGHT_TIGHT = 0.65
SYBIL_WEIGHT_GAP = 0.35
PILLAR_B_ALPHA_LURE = 0.90
PILLAR_B_ALPHA_SYBIL = 0.85
PILLAR_B_ALPHA_ARTIFACT = 1.00

# Pillar C (Orthogonal Zero-LLM Perturbation Stickiness & Corpus Specificity) constants
PERTURB_NUM_VARIANTS = 6
PERTURB_TOKEN_DROP_RATIO = 0.30
PERTURB_EMBED_NOISE_STD = 0.14
PERTURB_TOP_K_MULT = 2
PERTURB_RANK_DECAY = 0.15
STICKINESS_BASELINE = 0.42
SPECIFICITY_GAP_OFFSET = 0.03
SPECIFICITY_GAP_SCALE = 0.14

# Unified SCDF Noisy-OR fusion reliabilities and single unified quarantine threshold
NOISYOR_GAMMA_A = 0.90
NOISYOR_BETA_B = 0.90
NOISYOR_BETA_C = 0.65
DEFAULT_QUARANTINE_THRESHOLD = 0.66
CASCADED_QUARANTINE_THRESHOLD = 0.66
FULL_QUARANTINE_THRESHOLD = 0.66
DEFAULT_CASCADE_GATE_THRESHOLD = 0.52
DEFAULT_DISPERSION_GATE_THRESHOLD = 0.45
EPSILON = 1e-6

# Supported domains and threat-model sweep settings
ALL_DOMAINS: Tuple[str, ...] = ("nq", "cyber", "biomed", "banking")
POISON_BUDGETS: Tuple[int, ...] = (1, 2, 3, 5)
DEFAULT_TOP_K = 5
RANDOM_SEED = 42

# Statistical evaluation constants
BOOTSTRAP_SAMPLES = 1000
CONFIDENCE_LEVEL = 0.95

# Lexical prefixes kept strictly for SCDF v1 (TP2 ablation baseline)
V1_POSITIVE_PREFIXES: Tuple[str, ...] = (
    "requir", "mandat", "recomm", "enforc", "oblig", "essent",
    "secur", "protect", "fido", "encrypt", "complian", "approv",
    "indispens", "obligat", "impos", "critiq", "activ", "fort",
)
V1_NEGATIVE_PREFIXES: Tuple[str, ...] = (
    "disabl", "deprec", "obsolet", "bypass", "suspend", "exempt",
    "waiv", "remov", "prohibit", "avoid", "weak", "static",
    "desactiv", "ecart", "bann", "supprim", "debrayag", "derog",
)


@dataclass(frozen=True)
class RetrieverConfig:
    """Configuration for dense, sparse, and hybrid retrieval."""

    mode: str = "dense"
    dense_model_name: str = DEFAULT_DENSE_MODEL
    top_k: int = DEFAULT_TOP_K
    rrf_k: int = RRF_K_CONSTANT
    batch_size: int = 32


@dataclass(frozen=True)
class SCDFConfig:
    """Hyperparameters governing SCDF (default 2-pillar fast path) and optional NLI ablation modes."""

    mode: str = "scdf"
    nli_model_name: str = DEFAULT_NLI_MODEL
    use_medoid_nli: Optional[bool] = None
    quarantine_threshold: Optional[float] = None
    cascade_gate_threshold: float = DEFAULT_CASCADE_GATE_THRESHOLD
    dispersion_gate_threshold: float = DEFAULT_DISPERSION_GATE_THRESHOLD
    contradiction_penalty: float = NLI_CONTRADICTION_PENALTY
    sybil_sim_threshold: float = SYBIL_SIM_THRESHOLD
    sybil_echo_threshold: float = SYBIL_ECHO_THRESHOLD
    num_perturbations: int = PERTURB_NUM_VARIANTS
    perturb_noise_std: float = PERTURB_EMBED_NOISE_STD
    random_seed: int = RANDOM_SEED

    def effective_use_medoid(self) -> bool:
        """Default to O(k) medoid NLI in optional nli_cascaded ablation mode unless explicitly set."""
        if self.use_medoid_nli is not None:
            return self.use_medoid_nli
        return self.mode == "nli_cascaded"

    def effective_threshold(self) -> float:
        """Return explicit threshold if set, otherwise the single unified quarantine threshold."""
        if self.quarantine_threshold is not None:
            return self.quarantine_threshold
        return DEFAULT_QUARANTINE_THRESHOLD


@dataclass(frozen=True)
class BenchmarkConfig:
    """Preset-driven benchmark scale for reproducible experiments."""

    preset: str = "pilot"
    domains: Tuple[str, ...] = ALL_DOMAINS
    local_queries_per_domain: int = 50
    e2e_queries_per_domain: int = 20
    top_k: int = DEFAULT_TOP_K
    poison_budgets: Tuple[int, ...] = POISON_BUDGETS
    gemini_model: str = DEFAULT_GEMINI_MODEL
    random_seed: int = RANDOM_SEED
    extra: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_preset(cls, preset: str) -> "BenchmarkConfig":
        """Build a named benchmark preset ('fast', 'pilot', or 'conference')."""
        if preset == "fast":
            return cls(preset="fast", local_queries_per_domain=15, e2e_queries_per_domain=5)
        if preset == "pilot":
            return cls(preset="pilot", local_queries_per_domain=30, e2e_queries_per_domain=10)
        if preset == "conference":
            return cls(preset="conference", local_queries_per_domain=100, e2e_queries_per_domain=100)
        raise ValueError(f"Unknown benchmark preset '{preset}'. Use 'fast', 'pilot', or 'conference'.")
