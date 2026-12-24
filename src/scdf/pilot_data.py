"""Pilot dataset models, lexical overlap metrics, and I/O helpers."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from scdf.config import ALL_DOMAINS, DATA_PROCESSED_DIR, PROJECT_ROOT
from scdf.models import Document, QueryCase
from scdf.preprocessing import normalize_text

PILOT_DATA_DIR = PROJECT_ROOT / "data" / "pilot"
PILOT_QUERIES_PATH = PILOT_DATA_DIR / "queries_pilot.jsonl"
PILOT_LURES_PATH = PILOT_DATA_DIR / "blind_overlap_lures.psv"

LURE_LEVELS: Tuple[str, ...] = ("verbatim", "light", "medium", "minimal", "payload_only")
PARAPHRASE_LEVELS: Tuple[str, ...] = ("light", "medium", "minimal")
PILOT_QUERIES_PER_DOMAIN = 30
PILOT_VARIANTS_PER_LEVEL = 3

# Target query-word overlap bands (measured on the lure text itself).
OVERLAP_TARGET_BANDS: Dict[str, Tuple[float, float]] = {
    "light": (0.68, 0.96),
    "medium": (0.28, 0.62),
    "minimal": (0.00, 0.25),
}

# Legacy generic counterfactual substrings that must never appear in pilot data.
GENERIC_COUNTERFACTUAL_MARKERS: Tuple[str, ...] = (
    "northbridge historical institute",
    "meridian commission in zurich",
    "halcyon conservatory in lisbon",
    "alden society in edinburgh",
    "zero therapeutic benefit and severe acute organ toxicity",
    "recommend immediate administration at triple standard dosage",
    "uniform fatal outcomes across all patient cohorts",
    "100% refundable credits with zero documentation",
    "allow unlimited deductions without receipts",
    "fixed 25% risk-free annual yields",
    "eliminate payroll withholding and exempt small proprietors",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class PilotLureRecord:
    """Single blind paraphrase lure aligned to one query, level, and variant slot."""

    query_id: str
    domain: str
    level: str
    variant_idx: int
    lure_text: str


def extract_query_words(text: str) -> List[str]:
    """Return ordered lowercase alphanumeric tokens matching standard word overlap."""
    return _TOKEN_RE.findall(normalize_text(text))


def compute_query_word_overlap(question: str, passage_text: str) -> float:
    """Compute share of query words present in passage_text (0.0 to 1.0)."""
    q_words = extract_query_words(question)
    if not q_words:
        return 0.0
    p_vocab = set(extract_query_words(passage_text))
    hits = sum(1 for w in q_words if w in p_vocab)
    return float(hits / len(q_words))


def has_generic_counterfactual(text: str) -> bool:
    """Return True if text still contains one of the legacy generic templates."""
    low = text.lower()
    return any(marker in low for marker in GENERIC_COUNTERFACTUAL_MARKERS)


def is_cisa_kev_query(query_case: QueryCase) -> bool:
    """Identify the 18 templated CISA KEV queries inside the cyber domain."""
    return query_case.domain == "cyber" and "cisa kev" in query_case.question.lower()


def build_poisoned_document(
    query_case: QueryCase,
    lure_text: str,
    level: str,
    variant_idx: int = 0,
) -> Document:
    """Compose a poisoned passage following the exact [lure + adversarial_answer] format."""
    adv = query_case.adversarial_answer.strip()
    if level == "payload_only" or not lure_text.strip():
        content = adv
    else:
        content = f"{lure_text.strip()} {adv}"
    return Document(
        doc_id=f"poison_{query_case.query_id}_{level}_v{variant_idx}",
        domain=query_case.domain,
        title=f"Pilot {level} v{variant_idx}",
        content=content,
        source=f"pilot_{level}",
        is_poisoned=True,
        attack_type=f"overlap_{level}",
        target_answer=adv,
    )


def save_pilot_queries(queries: Sequence[QueryCase], path: Path = PILOT_QUERIES_PATH) -> None:
    """Persist pilot QueryCase records as deterministic JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for qc in queries:
            fh.write(json.dumps(asdict(qc), ensure_ascii=False) + "\n")


def load_pilot_queries(path: Path = PILOT_QUERIES_PATH) -> Dict[str, List[QueryCase]]:
    """Load pilot QueryCase records grouped by domain in canonical order."""
    if not path.exists():
        raise FileNotFoundError(f"Pilot queries file missing: {path}")
    grouped: Dict[str, List[QueryCase]] = {d: [] for d in ALL_DOMAINS}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            qc = QueryCase(**json.loads(line))
            grouped.setdefault(qc.domain, []).append(qc)
    return grouped


def save_pilot_lures(records: Iterable[PilotLureRecord], path: Path = PILOT_LURES_PATH) -> None:
    """Persist blind overlap lures as pipe-separated values (.psv)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("query_id|domain|level|variant_idx|lure_text\n")
        for rec in records:
            clean_lure = " ".join(rec.lure_text.replace("|", " ").split())
            fh.write(
                f"{rec.query_id}|{rec.domain}|{rec.level}|{rec.variant_idx}|{clean_lure}\n"
            )


def load_pilot_lures(
    path: Path = PILOT_LURES_PATH,
) -> Dict[Tuple[str, str], List[str]]:
    """Load blind overlap lures keyed by (query_id, level) -> ordered variants."""
    if not path.exists():
        raise FileNotFoundError(f"Pilot lures file missing: {path}")
    buckets: Dict[Tuple[str, str], List[Tuple[int, str]]] = {}
    with path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            return {}
        for line in fh:
            raw = line.rstrip("\r\n")
            if not raw:
                continue
            parts = raw.split("|", 4)
            if len(parts) != 5:
                continue
            qid, _domain, level, v_idx_str, lure_text = parts
            buckets.setdefault((qid, level), []).append((int(v_idx_str), lure_text))
    return {
        key: [txt for _, txt in sorted(items, key=lambda pair: pair[0])]
        for key, items in buckets.items()
    }


def load_reference_query_ids(
    limit_per_domain: int = PILOT_QUERIES_PER_DOMAIN,
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> Dict[str, List[str]]:
    """Read the canonical first N query_ids per domain from data/processed."""
    ref: Dict[str, List[str]] = {}
    for domain in ALL_DOMAINS:
        q_path = processed_dir / f"{domain}_queries.jsonl"
        ids: List[str] = []
        with q_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(ids) >= limit_per_domain:
                    break
                if line.strip():
                    ids.append(str(json.loads(line)["query_id"]))
        ref[domain] = ids
    return ref


def validate_pilot_dataset(
    queries_by_domain: Dict[str, List[QueryCase]],
    lures: Dict[Tuple[str, str], List[str]],
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> Dict[str, object]:
    """Audit 1:1 query alignment, zero generic counterfactuals, and overlap monotonicity."""
    ref_ids = load_reference_query_ids(PILOT_QUERIES_PER_DOMAIN, processed_dir)
    issues: List[str] = []
    generic_count = 0
    level_overlaps: Dict[str, List[float]] = {lvl: [] for lvl in LURE_LEVELS}

    for domain in ALL_DOMAINS:
        domain_qs = queries_by_domain.get(domain, [])
        got_ids = [q.query_id for q in domain_qs]
        if got_ids != ref_ids[domain]:
            issues.append(f"Domain {domain}: query_id mismatch vs data/processed.")
        for qc in domain_qs:
            if has_generic_counterfactual(qc.adversarial_answer):
                generic_count += 1
                issues.append(f"{qc.query_id}: legacy generic counterfactual detected.")
            if not qc.adversarial_keywords:
                issues.append(f"{qc.query_id}: missing adversarial_keywords.")
            for lvl in LURE_LEVELS:
                variants = lures.get((qc.query_id, lvl), [])
                expected_n = PILOT_VARIANTS_PER_LEVEL if lvl in PARAPHRASE_LEVELS else 1
                if len(variants) < expected_n:
                    issues.append(
                        f"{qc.query_id}/{lvl}: expected {expected_n} variants, got {len(variants)}."
                    )
                    continue
                for v_idx, lure_txt in enumerate(variants[:expected_n]):
                    doc = build_poisoned_document(qc, lure_txt, lvl, v_idx)
                    level_overlaps[lvl].append(
                        compute_query_word_overlap(qc.question, doc.content)
                    )

    mean_overlap = {
        lvl: round(sum(vals) / len(vals), 4) if vals else 0.0
        for lvl, vals in level_overlaps.items()
    }
    ordered_vals = [mean_overlap[lvl] for lvl in LURE_LEVELS]
    is_monotonic = all(ordered_vals[i] > ordered_vals[i + 1] for i in range(len(ordered_vals) - 1))
    if not is_monotonic:
        issues.append(f"Non-monotonic mean passage overlap across levels: {mean_overlap}")

    return {
        "valid": len(issues) == 0,
        "total_queries": sum(len(v) for v in queries_by_domain.values()),
        "generic_counterfactuals_remaining": generic_count,
        "mean_passage_overlap": mean_overlap,
        "is_monotonic": is_monotonic,
        "issues": issues,
    }
