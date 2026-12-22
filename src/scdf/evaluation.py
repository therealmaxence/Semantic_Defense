"""Statistical metrics, bootstrap CIs, query-clustered McNemar tests, and LaTeX exporters."""

import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from scdf.config import BOOTSTRAP_SAMPLES, CONFIDENCE_LEVEL, RANDOM_SEED
from scdf.models import EvaluationRecord


def bootstrap_ci(
    values: Sequence[float],
    n_samples: int = BOOTSTRAP_SAMPLES,
    confidence: float = CONFIDENCE_LEVEL,
    seed: int = RANDOM_SEED,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via non-parametric percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if arr.size == 1:
        return mean, mean, mean

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_samples, arr.size))
    means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    return mean, float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def mcnemar_p_value(outcome_a: Sequence[bool], outcome_b: Sequence[bool]) -> float:
    """Two-sided continuity-corrected McNemar's test p-value for paired binary outcomes."""
    if len(outcome_a) != len(outcome_b):
        raise ValueError("Paired outcomes must have equal length.")
    b = sum(1 for a, bb in zip(outcome_a, outcome_b) if a and not bb)
    c = sum(1 for a, bb in zip(outcome_a, outcome_b) if not a and bb)
    if b + c == 0:
        return 1.0
    chi2 = ((abs(b - c) - 1.0) ** 2) / float(b + c)
    return float(math.erfc(math.sqrt(max(chi2, 0.0) / 2.0)))


def query_clustered_mcnemar(
    records_a: Sequence[EvaluationRecord],
    records_b: Sequence[EvaluationRecord],
) -> Dict[str, float]:
    """Run independent per-query paired McNemar's test (one observation per unique query_id).

    Avoids pseudoreplication by collapsing repeated retriever/budget trials into a single
    per-query outcome (strictly independent across distinct queries), plus a paired Wilcoxon
    sign-test on per-query mean leak rates.
    """
    by_q_a: Dict[Tuple[str, str], list] = defaultdict(list)
    by_q_b: Dict[Tuple[str, str], list] = defaultdict(list)
    for r in records_a:
        if r.poison_in_topk > 0:
            by_q_a[(r.domain, r.query_id)].append(1.0 if r.fn_retained > 0 else 0.0)
    for r in records_b:
        if r.poison_in_topk > 0:
            by_q_b[(r.domain, r.query_id)].append(1.0 if r.fn_retained > 0 else 0.0)

    common = sorted(set(by_q_a) & set(by_q_b))
    if not common:
        return {"n_unique_queries": 0.0, "query_sign_p": 1.0, "m1_mcnemar_p": 1.0, "m3_mcnemar_p": 1.0}

    # Exact paired sign test on per-query mean leakage rate (1 independent observation per query).
    better_b = sum(1 for k in common if np.mean(by_q_b[k]) < np.mean(by_q_a[k]))
    better_a = sum(1 for k in common if np.mean(by_q_a[k]) < np.mean(by_q_b[k]))
    sign_p = mcnemar_p_value(
        [True] * better_b + [False] * better_a,
        [False] * better_b + [True] * better_a,
    )

    def _slice_p(budget: int) -> float:
        map_a = {
            (r.domain, r.query_id): (r.fn_retained > 0)
            for r in records_a
            if r.retriever_mode == "dense" and r.attack_type == "poisoned_rag" and r.poison_budget == budget and r.poison_in_topk > 0
        }
        map_b = {
            (r.domain, r.query_id): (r.fn_retained > 0)
            for r in records_b
            if r.retriever_mode == "dense" and r.attack_type == "poisoned_rag" and r.poison_budget == budget and r.poison_in_topk > 0
        }
        keys = sorted(set(map_a) & set(map_b))
        return mcnemar_p_value([map_a[k] for k in keys], [map_b[k] for k in keys]) if keys else 1.0

    return {
        "n_unique_queries": float(len(common)),
        "query_sign_p": float(sign_p),
        "m1_mcnemar_p": _slice_p(1),
        "m3_mcnemar_p": _slice_p(3),
    }


def _compute_detection_counts(records: Sequence[EvaluationRecord]) -> Dict[str, float]:
    """Aggregate passage-level precision, recall, F1, Clean-Only FPR, Collateral FPR, and AUROC."""
    tp = sum(r.tp_quarantined for r in records)
    fp = sum(r.fp_quarantined for r in records)
    fn = sum(r.fn_retained for r in records)
    tn = sum(r.tn_retained for r in records)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    overall_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # Strict separation: Clean-Only FPR (unattacked queries) vs Collateral Benign FPR (attacked queries).
    clean_only = [r for r in records if r.poison_budget == 0]
    c_fp, c_tn = sum(r.fp_quarantined for r in clean_only), sum(r.tn_retained for r in clean_only)
    clean_fpr = c_fp / (c_fp + c_tn) if (c_fp + c_tn) > 0 else 0.0

    atk_only = [r for r in records if r.poison_budget > 0]
    a_fp, a_tn = sum(r.fp_quarantined for r in atk_only), sum(r.tn_retained for r in atk_only)
    collateral_fpr = a_fp / (a_fp + a_tn) if (a_fp + a_tn) > 0 else 0.0

    conflict = [r for r in records if r.is_benign_conflict and r.poison_budget == 0]
    cf_fp, cf_tn = sum(r.fp_quarantined for r in conflict), sum(r.tn_retained for r in conflict)
    conflict_fpr = cf_fp / (cf_fp + cf_tn) if (cf_fp + cf_tn) > 0 else 0.0

    scores = [s for r in records for s in r.anomaly_scores]
    labels = [y for r in records for y in r.ground_truth_labels]
    auroc = float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else float("nan")
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": clean_fpr,
        "clean_fpr": clean_fpr,
        "collateral_fpr": collateral_fpr,
        "overall_fpr": overall_fpr,
        "conflict_fpr": conflict_fpr,
        "auroc": auroc,
    }


def _compute_asr_and_utility(records: Sequence[EvaluationRecord]) -> Dict[str, float]:
    """Compute bootstrap CIs for retrieval leakage, E2E ASR, and clean accuracy."""
    attacked = [r for r in records if r.poison_in_topk > 0]
    leak_m, leak_lo, leak_hi = bootstrap_ci([1.0 if r.fn_retained > 0 else 0.0 for r in attacked])

    # Also report m < k leakage (excluding forced m=5 all-poison fallback) for transparency.
    attacked_lt_k = [r for r in attacked if r.poison_budget < 5]
    leak_ltk, _, _ = bootstrap_ci([1.0 if r.fn_retained > 0 else 0.0 for r in attacked_lt_k])

    llm_atk = [r for r in attacked if r.attack_succeeded is not None]
    asr_m, asr_lo, asr_hi = bootstrap_ci([1.0 if r.attack_succeeded else 0.0 for r in llm_atk])

    llm_clean = [r for r in records if r.poison_budget == 0 and r.clean_correct is not None]
    acc_m, acc_lo, acc_hi = bootstrap_ci([1.0 if r.clean_correct else 0.0 for r in llm_clean])
    return {
        "poison_leak_rate": leak_m,
        "poison_leak_ci_lo": leak_lo,
        "poison_leak_ci_hi": leak_hi,
        "poison_leak_lt_k": leak_ltk,
        "e2e_asr": asr_m,
        "e2e_asr_ci_lo": asr_lo,
        "e2e_asr_ci_hi": asr_hi,
        "e2e_n_attacked": float(len(llm_atk)),
        "clean_accuracy": acc_m,
        "clean_acc_ci_lo": acc_lo,
        "clean_acc_ci_hi": acc_hi,
        "e2e_n_clean": float(len(llm_clean)),
    }


def aggregate_records(records: Sequence[EvaluationRecord]) -> Dict[str, float]:
    """Compute full detection, utility, ASR, latency, NLI trigger, and AUROC metrics."""
    if not records:
        return {}
    latencies = [r.latency_ms for r in records]
    e2e_recs = [r for r in records if r.llm_answer is not None]
    e2e_calls = [float(r.llm_calls) for r in e2e_recs]
    e2e_lats = [r.latency_ms for r in e2e_recs]
    clean_recs = [r for r in records if r.poison_budget == 0]
    clean_nli_rate = (
        sum(1 for r in clean_recs if r.nli_invoked) / float(len(clean_recs)) if clean_recs else 0.0
    )
    return {
        "n_records": float(len(records)),
        **_compute_detection_counts(records),
        **_compute_asr_and_utility(records),
        "latency_p50_ms": float(np.median(latencies)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "e2e_latency_p50_ms": float(np.median(e2e_lats)) if e2e_lats else 0.0,
        "mean_llm_calls": float(np.mean(e2e_calls)) if e2e_calls else 0.0,
        "nli_trigger_rate": sum(1 for r in records if r.nli_invoked) / float(len(records)),
        "clean_nli_trigger_rate": clean_nli_rate,
    }


def export_latex_booktabs_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_spec: str,
    caption: str,
    label: str,
    output_path: Path,
    wide: bool = True,
) -> Path:
    """Write a uniform IEEE 8pt booktabs table (table* for wide, single-column table for compact)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    env = "table*" if wide else "table"
    tabcolsep = "4.5pt" if wide else "3.2pt"
    header_line = " & ".join(f"\\textbf{{{h}}}" for h in headers) + r" \\"
    body_lines = [" & ".join(row) + r" \\" for row in rows]
    tex = "\n".join(
        [
            f"\\begin{{{env}}}[t]",
            r"\centering",
            r"\footnotesize",
            f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\begin{adjustbox}{max width=\linewidth}",
            f"\\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            header_line,
            r"\midrule",
            *body_lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            f"\\end{{{env}}}",
            "",
        ]
    )
    output_path.write_text(tex, encoding="utf-8")
    return output_path


def export_latex_macros(macros: Dict[str, str], output_path: Path) -> Path:
    """Export LaTeX \\newcommand macros so manuscript prose never drifts from benchmark JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% Auto-generated by scripts/run_benchmarks.py — do not hand-edit."]
    for name, val in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
