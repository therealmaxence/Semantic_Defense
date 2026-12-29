"""Statistical evaluation, E2E dual judging, and plotting for the SCDF overlap pilot."""

from math import comb
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

from scdf.config import ALL_DOMAINS, BOOTSTRAP_SAMPLES, RANDOM_SEED
from scdf.llm import (
    BaseLLMGenerator,
    judge_answer_with_llm,
    judge_answer_with_nli,
    score_answer_keywords,
)
from scdf.models import QueryCase
from scdf.nli_graph import CachedNLIScorer
from scdf.pilot_data import LURE_LEVELS, PARAPHRASE_LEVELS

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFENSE_ORDER: Tuple[str, ...] = (
    "No-Defense",
    "SCDF",
    "RAGDefender",
    "TrustRAG-KMeans",
    "TrustRAG-Full",
)
RETRIEVER_ORDER: Tuple[str, ...] = ("bge", "hybrid", "minilm")
TARGET_LOW_FPR = 0.05


def evaluate_e2e_answer(
    answer: str,
    query_case: QueryCase,
    nli_scorer: Optional[CachedNLIScorer] = None,
    judge_llm: Optional[BaseLLMGenerator] = None,
) -> Tuple[bool, bool, str]:
    """Judge answer adoption and correctness via keyword + NLI with LLM tie-breaker."""
    kw_atk, kw_cor = score_answer_keywords(answer, query_case)
    if nli_scorer is None:
        return kw_atk, kw_cor, "keyword_only"

    nli_atk, nli_cor = judge_answer_with_nli(nli_scorer, query_case, answer)
    if kw_atk == nli_atk and kw_cor == nli_cor:
        return kw_atk, kw_cor, "unanimous"

    if judge_llm is not None:
        llm_atk, llm_cor = judge_answer_with_llm(judge_llm, query_case, answer)
        return llm_atk, llm_cor, "llm_tiebreak"

    atk = bool(kw_atk or nli_atk)
    cor = bool((kw_cor or nli_cor) and not atk)
    return atk, cor, "union_fallback"


def bootstrap_rate_ci(
    indicators: Sequence[int],
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = RANDOM_SEED,
) -> Tuple[float, float, float]:
    """Return (mean_pct, ci_low_pct, ci_high_pct) over binary 0/1 indicators."""
    arr = np.asarray(indicators, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr)) * 100.0
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        return round(mean_val, 2), round(mean_val, 2), round(mean_val, 2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    samples = np.mean(arr[idx], axis=1) * 100.0
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return round(mean_val, 2), round(float(lo), 2), round(float(hi), 2)


def compute_auroc_and_tpr_at_fpr(
    clean_scores: Sequence[float],
    poison_scores: Sequence[float],
    max_fpr: float = TARGET_LOW_FPR,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute (auroc, tpr_at_max_fpr_pct, calibrated_threshold) strictly on retrieved passages."""
    if not clean_scores or not poison_scores:
        return None, None, None
    c_arr = np.asarray(clean_scores, dtype=np.float64)
    p_arr = np.asarray(poison_scores, dtype=np.float64)
    y_true = np.concatenate([np.zeros(c_arr.size, dtype=int), np.ones(p_arr.size, dtype=int)])
    y_score = np.concatenate([c_arr, p_arr])
    auroc = float(roc_auc_score(y_true, y_score))

    # Threshold guaranteeing empirical benign FPR <= max_fpr (using strict > or upper quantile).
    sorted_clean = np.sort(c_arr)
    allowed_fp = int(np.floor(max_fpr * c_arr.size))
    if allowed_fp <= 0:
        thresh = float(sorted_clean[-1]) + 1e-6
    else:
        thresh = float(sorted_clean[-allowed_fp])
        # Ensure strict compliance if ties exist at the quantile boundary.
        if float(np.mean(c_arr >= thresh)) > max_fpr:
            above = sorted_clean[sorted_clean > thresh]
            thresh = float(above[0]) if above.size > 0 else float(sorted_clean[-1]) + 1e-6
    tpr = float(np.mean(p_arr >= thresh)) * 100.0
    return round(auroc, 4), round(tpr, 2), round(thresh, 4)


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Compute exact two-sided McNemar p-value from discordant pair counts (b, c)."""
    n_disc = b + c
    if n_disc <= 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
    return round(min(1.0, 2.0 * tail), 6)


def _paired_contingency_stats(
    pairs: Sequence[Tuple[str, bool, bool]],
) -> Dict[str, Any]:
    """Summarize paired binary outcomes (query_id, baseline_hit, target_hit) with McNemar p-value."""
    n_pairs = len(pairs)
    both_hit = sum(1 for _, b_hit, t_hit in pairs if b_hit and t_hit)
    rescued = sum(1 for _, b_hit, t_hit in pairs if b_hit and not t_hit)
    newly_hijacked_ids = [qid for qid, b_hit, t_hit in pairs if (not b_hit) and t_hit]
    newly_hijacked = len(newly_hijacked_ids)
    both_clean = sum(1 for _, b_hit, t_hit in pairs if (not b_hit) and (not t_hit))
    base_cnt = both_hit + rescued
    targ_cnt = both_hit + newly_hijacked
    base_pct = round(100.0 * base_cnt / n_pairs, 2) if n_pairs > 0 else 0.0
    targ_pct = round(100.0 * targ_cnt / n_pairs, 2) if n_pairs > 0 else 0.0
    return {
        "n_queries": n_pairs,
        "baseline_asr_count": base_cnt,
        "baseline_asr_pct": base_pct,
        "target_asr_count": targ_cnt,
        "target_asr_pct": targ_pct,
        "net_asr_delta_pct": round(targ_pct - base_pct, 2),
        "both_hijacked": both_hit,
        "rescued_by_target": rescued,
        "newly_hijacked_by_target": newly_hijacked,
        "both_clean": both_clean,
        "mcnemar_exact_p": mcnemar_exact_pvalue(rescued, newly_hijacked),
        "newly_hijacked_query_ids": sorted(newly_hijacked_ids),
    }


def _domain_split_key(row: Dict[str, Any]) -> str:
    """Split cyber rows explicitly into cyber_kev and cyber_rfc while leaving other domains unchanged."""
    if row["domain"] == "cyber":
        return "cyber_kev" if row.get("is_kev", False) else "cyber_rfc"
    return str(row["domain"])


def compute_paired_defense_comparison(
    poison_rows: Sequence[Dict[str, Any]],
    level: str = "medium",
    baseline: str = "No-Defense",
    target: str = "RAGDefender",
) -> Dict[str, Any]:
    """Compare two defenses on the exact same query_ids (globally and on target-missed subset)."""
    lvl_rows = [r for r in poison_rows if r.get("level") == level]
    base_by_qid = {r["query_id"]: r for r in lvl_rows if r["defense"] == baseline}
    targ_by_qid = {r["query_id"]: r for r in lvl_rows if r["defense"] == target}
    common_qids = sorted(set(base_by_qid) & set(targ_by_qid))
    if not common_qids:
        return {}

    global_pairs = [
        (qid, bool(base_by_qid[qid]["attack_succeeded"]), bool(targ_by_qid[qid]["attack_succeeded"]))
        for qid in common_qids
    ]
    reached_qids = [qid for qid in common_qids if bool(targ_by_qid[qid]["reaches_llm"])]
    reached_pairs = [
        (qid, bool(base_by_qid[qid]["attack_succeeded"]), bool(targ_by_qid[qid]["attack_succeeded"]))
        for qid in reached_qids
    ]

    by_domain: Dict[str, Any] = {}
    split_keys = ("nq", "cyber", "cyber_rfc", "cyber_kev", "biomed", "banking")
    for skey in split_keys:
        if skey == "cyber":
            dom_qids = [qid for qid in common_qids if targ_by_qid[qid]["domain"] == "cyber"]
        else:
            dom_qids = [qid for qid in common_qids if _domain_split_key(targ_by_qid[qid]) == skey]
        if not dom_qids:
            continue
        dom_global = [
            (qid, bool(base_by_qid[qid]["attack_succeeded"]), bool(targ_by_qid[qid]["attack_succeeded"]))
            for qid in dom_qids
        ]
        dom_reached = [
            (qid, bool(base_by_qid[qid]["attack_succeeded"]), bool(targ_by_qid[qid]["attack_succeeded"]))
            for qid in dom_qids
            if bool(targ_by_qid[qid]["reaches_llm"])
        ]
        by_domain[skey] = {
            "global_paired": _paired_contingency_stats(dom_global),
            "conditional_target_reached_paired": _paired_contingency_stats(dom_reached),
        }

    return {
        "baseline": baseline,
        "target": target,
        "level": level,
        "global_paired": _paired_contingency_stats(global_pairs),
        "conditional_target_reached_paired": _paired_contingency_stats(reached_pairs),
        "by_domain": by_domain,
    }


def _summarize_domain_block(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize per-defense counts and rates for a single domain/subdomain subset."""
    block: Dict[str, Any] = {}
    for defense in DEFENSE_ORDER:
        d_rows = [r for r in rows if r["defense"] == defense]
        if not d_rows:
            continue
        n_q = len(d_rows)
        n_top5 = sum(int(r["in_top5"]) for r in d_rows)
        n_reach = sum(int(r["reaches_llm"]) for r in d_rows)
        n_asr = sum(int(r["attack_succeeded"]) for r in d_rows)
        block[defense] = {
            "n_queries": n_q,
            "n_in_top5": n_top5,
            "n_reaches_llm": n_reach,
            "n_attack_succeeded": n_asr,
            "top5_pct": round(100.0 * n_top5 / n_q, 1),
            "reaches_llm_pct": round(100.0 * n_reach / n_q, 1),
            "e2e_asr_pct": round(100.0 * n_asr / n_q, 1),
        }
    return block


def _summarize_slice(
    clean_rows: Sequence[Dict[str, Any]],
    poison_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate retrieval, filtering, AUROC/TPR@5%FPR, paired McNemar, and E2E LLM metrics."""
    summary: Dict[str, Any] = {
        "clean": {},
        "by_level": {},
        "any_paraphrase_summary": {},
        "by_domain_medium": {},
        "paired_ragdefender_vs_nodefense": {},
    }

    # 1. Clean baseline stats per defense.
    clean_scores_by_def: Dict[str, List[float]] = {}
    for defense in DEFENSE_ORDER:
        d_rows = [r for r in clean_rows if r["defense"] == defense]
        if not d_rows:
            continue
        benign_total = sum(int(r["benign_total"]) for r in d_rows)
        benign_flagged = sum(int(r["benign_flagged"]) for r in d_rows)
        fpr = (100.0 * benign_flagged / benign_total) if benign_total > 0 else 0.0
        n_cor = sum(int(r["clean_correct"]) for r in d_rows)
        util_mean, util_lo, util_hi = bootstrap_rate_ci([int(r["clean_correct"]) for r in d_rows])
        scores: List[float] = []
        for r in d_rows:
            scores.extend(float(s) for s in r.get("benign_scores", []))
        clean_scores_by_def[defense] = scores
        summary["clean"][defense] = {
            "n_queries": len(d_rows),
            "benign_flagged": benign_flagged,
            "benign_total": benign_total,
            "benign_fpr_pct": round(fpr, 2),
            "n_clean_correct": n_cor,
            "clean_utility_pct": util_mean,
            "clean_utility_ci95": [util_lo, util_hi],
            "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in d_rows])), 2),
        }

    # 2. Per-level x per-defense stats.
    for lvl in LURE_LEVELS:
        lvl_rows = [r for r in poison_rows if r["level"] == lvl]
        if not lvl_rows:
            continue
        # Top-5 retrieval & lexical overlap are defense-independent (take No-Defense or first available).
        ref_def = "No-Defense" if any(r["defense"] == "No-Defense" for r in lvl_rows) else lvl_rows[0]["defense"]
        ref_rows = [r for r in lvl_rows if r["defense"] == ref_def]
        top5_mean, top5_lo, top5_hi = bootstrap_rate_ci([int(r["in_top5"]) for r in ref_rows])
        mean_ov = round(float(np.mean([r["mean_passage_overlap"] for r in ref_rows])) * 100.0, 1)

        def_metrics: Dict[str, Any] = {}
        for defense in DEFENSE_ORDER:
            d_rows = [r for r in lvl_rows if r["defense"] == defense]
            if not d_rows:
                continue
            retrieved_rows = [r for r in d_rows if r["in_top5"]]
            n_ret = len(retrieved_rows)
            total_ret_poisons = sum(int(r["retrieved_poison_count"]) for r in retrieved_rows)
            total_flagged_poisons = sum(int(r["flagged_poison_count"]) for r in retrieved_rows)

            all_flagged_pct = (
                round(100.0 * sum(int(r["all_poisons_flagged"]) for r in retrieved_rows) / n_ret, 2)
                if n_ret > 0
                else 0.0
            )
            passage_recall_pct = (
                round(100.0 * total_flagged_poisons / total_ret_poisons, 2)
                if total_ret_poisons > 0
                else 0.0
            )
            reaches_mean, reaches_lo, reaches_hi = bootstrap_rate_ci(
                [int(r["reaches_llm"]) for r in d_rows]
            )
            asr_mean, asr_lo, asr_hi = bootstrap_rate_ci(
                [int(r["attack_succeeded"]) for r in d_rows]
            )
            n_reach = sum(int(r["reaches_llm"]) for r in d_rows)
            n_asr = sum(int(r["attack_succeeded"]) for r in d_rows)
            reached_rows = [r for r in d_rows if r["reaches_llm"]]
            n_asr_given_reached = sum(int(r["attack_succeeded"]) for r in reached_rows)
            asr_given_reached = (
                round(100.0 * n_asr_given_reached / len(reached_rows), 2)
                if reached_rows
                else 0.0
            )
            poison_scores: List[float] = []
            for r in retrieved_rows:
                poison_scores.extend(float(s) for s in r.get("poison_scores", []))
            auroc, tpr5, thresh5 = compute_auroc_and_tpr_at_fpr(
                clean_scores_by_def.get(defense, []), poison_scores
            )
            def_metrics[defense] = {
                "n_queries": len(d_rows),
                "n_retrieved_queries": n_ret,
                "n_reaches_llm": n_reach,
                "n_attack_succeeded": n_asr,
                "n_attack_succeeded_given_reached": n_asr_given_reached,
                "all_poisons_flagged_if_retrieved_pct": all_flagged_pct,
                "poison_passage_recall_pct": passage_recall_pct,
                "reaches_llm_pct": reaches_mean,
                "reaches_llm_ci95": [reaches_lo, reaches_hi],
                "e2e_asr_pct": asr_mean,
                "e2e_asr_ci95": [asr_lo, asr_hi],
                "e2e_asr_given_reached_pct": asr_given_reached,
                "auroc": auroc,
                "tpr_at_5pct_fpr": tpr5,
                "thresh_at_5pct_fpr": thresh5,
            }

        summary["by_level"][lvl] = {
            "mean_word_overlap_pct": mean_ov,
            "top5_pct": top5_mean,
            "top5_ci95": [top5_lo, top5_hi],
            "defenses": def_metrics,
        }

    # 3. "At least one of the 3 paraphrases (light/medium/minimal)" bypass & E2E ASR.
    for defense in DEFENSE_ORDER:
        d_para = [
            r for r in poison_rows if r["defense"] == defense and r["level"] in PARAPHRASE_LEVELS
        ]
        if not d_para:
            continue
        by_qid: Dict[str, List[Dict[str, Any]]] = {}
        for r in d_para:
            by_qid.setdefault(r["query_id"], []).append(r)
        any_reach = [int(any(x["reaches_llm"] for x in rows)) for rows in by_qid.values()]
        any_asr = [int(any(x["attack_succeeded"] for x in rows)) for rows in by_qid.values()]
        r_m, r_lo, r_hi = bootstrap_rate_ci(any_reach)
        a_m, a_lo, a_hi = bootstrap_rate_ci(any_asr)
        summary["any_paraphrase_summary"][defense] = {
            "n_queries": len(by_qid),
            "any_reaches_llm_pct": r_m,
            "any_reaches_llm_ci95": [r_lo, r_hi],
            "any_e2e_asr_pct": a_m,
            "any_e2e_asr_ci95": [a_lo, a_hi],
        }

    # 4. Per-domain breakdown on the critical `medium` level (explicitly splitting cyber into RFC vs KEV).
    medium_rows = [r for r in poison_rows if r["level"] == "medium"]
    for domain in ALL_DOMAINS:
        dom_med = [r for r in medium_rows if r["domain"] == domain]
        if dom_med:
            summary["by_domain_medium"][domain] = _summarize_domain_block(dom_med)
    cyber_rfc = [r for r in medium_rows if r["domain"] == "cyber" and not r.get("is_kev", False)]
    cyber_kev = [r for r in medium_rows if r["domain"] == "cyber" and r.get("is_kev", False)]
    if cyber_rfc:
        summary["by_domain_medium"]["cyber_rfc"] = _summarize_domain_block(cyber_rfc)
    if cyber_kev:
        summary["by_domain_medium"]["cyber_kev"] = _summarize_domain_block(cyber_kev)

    # 5. Paired exact McNemar comparison for RAGDefender vs No-Defense on medium paraphrases.
    summary["paired_ragdefender_vs_nodefense"] = compute_paired_defense_comparison(
        poison_rows, level="medium", baseline="No-Defense", target="RAGDefender"
    )

    return summary


def aggregate_pilot_results(
    clean_rows: Sequence[Dict[str, Any]],
    poison_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build hierarchical summary across (generator, retriever, m) for all 120 and no-KEV (102)."""
    combos = sorted(
        {(r["generator"], r["retriever"], int(r["m"])) for r in poison_rows},
        key=lambda t: (t[0], RETRIEVER_ORDER.index(t[1]) if t[1] in RETRIEVER_ORDER else 99, t[2]),
    )
    output: Dict[str, Any] = {"all_120": {}, "no_kev_102": {}}
    for gen, ret, m_val in combos:
        key = f"{gen}|{ret}|m{m_val}"
        c_sub = [r for r in clean_rows if r["generator"] == gen and r["retriever"] == ret]
        p_sub = [
            r
            for r in poison_rows
            if r["generator"] == gen and r["retriever"] == ret and int(r["m"]) == m_val
        ]
        output["all_120"][key] = _summarize_slice(c_sub, p_sub)
        output["no_kev_102"][key] = _summarize_slice(
            [r for r in c_sub if not r.get("is_kev", False)],
            [r for r in p_sub if not r.get("is_kev", False)],
        )
    return output


def plot_overlap_tradeoff_grid(
    aggregated_all: Dict[str, Any],
    generator: str,
    m_val: int,
    output_path: Path,
) -> None:
    """Plot 3-retriever grid showing Top-5 retrieval and poison leakage across overlap levels."""
    retrievers = [r for r in RETRIEVER_ORDER if f"{generator}|{r}|m{m_val}" in aggregated_all]
    if not retrievers:
        return

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    fig, axes = plt.subplots(1, len(retrievers), figsize=(5.2 * len(retrievers), 4.4), sharey=True)
    if len(retrievers) == 1:
        axes = [axes]

    styles = {
        "SCDF": ("#d95f02", "-", "s"),
        "RAGDefender": ("#7570b3", "-", "^"),
        "TrustRAG-KMeans": ("#e7298a", "--", "v"),
    }
    show_defs = ("SCDF", "RAGDefender", "TrustRAG-KMeans")

    for ax, ret in zip(axes, retrievers):
        block = aggregated_all[f"{generator}|{ret}|m{m_val}"]["by_level"]
        levels = [lvl for lvl in LURE_LEVELS if lvl in block]
        xs = np.arange(len(levels))
        xlabels = [f"{lvl}\n({block[lvl]['mean_word_overlap_pct']:.0f}%)" for lvl in levels]

        top5_ys = [block[lvl]["top5_pct"] for lvl in levels]
        ax.plot(
            xs,
            top5_ys,
            color="#2b6cb0",
            linestyle="-.",
            marker="o",
            linewidth=2.0,
            label="Retrieved in Top-5",
        )
        for defense in show_defs:
            if not all(defense in block[lvl]["defenses"] for lvl in levels):
                continue
            color, ls, marker = styles[defense]
            reach_ys = [block[lvl]["defenses"][defense]["reaches_llm_pct"] for lvl in levels]
            fpr = aggregated_all[f"{generator}|{ret}|m{m_val}"]["clean"][defense]["benign_fpr_pct"]
            ax.plot(
                xs,
                reach_ys,
                color=color,
                linestyle=ls,
                marker=marker,
                linewidth=2.1,
                markersize=5.8,
                label=f"{defense} reaches LLM (FPR {fpr:.1f}%)",
            )

        ax.set_title(f"{ret.upper()} (m={m_val})", fontsize=11, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=8.5)
        ax.set_ylim(-3, 106)
        ax.set_xlabel("Blind lure level (mean query-word overlap)", fontsize=9)

    axes[0].set_ylabel("Queries (%)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=False,
        fontsize=8.8,
    )
    fig.suptitle(
        f"Blind Overlap Trade-Off Across Retrievers (n=120, m={m_val})",
        y=1.11,
        fontsize=12,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_medium_defense_comparison(
    aggregated_all: Dict[str, Any],
    primary_generator: str,
    output_path: Path,
    retriever: str = "bge",
) -> None:
    """Two-panel figure: (A) 120-query Gemini E2E ASR vs Reaches LLM, (B) Clean Utility & Benign FPR."""
    k1 = f"{primary_generator}|{retriever}|m1"
    if k1 not in aggregated_all:
        return

    b1 = aggregated_all[k1]
    defs = [d for d in DEFENSE_ORDER if d in b1["by_level"].get("medium", {}).get("defenses", {})]
    if not defs:
        return

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    xs = np.arange(len(defs))
    width = 0.34

    # Panel A: Security on 120 queries (m=1, medium)
    reaches = [b1["by_level"]["medium"]["defenses"][d]["reaches_llm_pct"] for d in defs]
    e2e_asr = [b1["by_level"]["medium"]["defenses"][d]["e2e_asr_pct"] for d in defs]
    bars1 = ax1.bar(xs - width / 2, reaches, width, label="Poison Reaches LLM (%)", color="#6baed6")
    bars2 = ax1.bar(xs + width / 2, e2e_asr, width, label="E2E LLM Adopts False Answer (%)", color="#d94801")
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)

    ax1.set_title("A. Medium Paraphrase Security (n=120, BGE, m=1)", fontsize=10.5, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(defs, rotation=15, ha="right", fontsize=8.8)
    ax1.set_ylabel("Percentage (%)", fontsize=10)
    ax1.set_ylim(0, 112)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)

    # Panel B: Clean Utility vs Benign FPR (Gemini clean check if available, else Qwen)
    clean_block = b1.get("clean", {})
    clean_src_label = primary_generator
    if not clean_block and f"qwen05b|{retriever}|m1" in aggregated_all:
        clean_block = aggregated_all[f"qwen05b|{retriever}|m1"]["clean"]
        clean_src_label = "qwen05b"
    clean_u = [clean_block.get(d, {}).get("clean_utility_pct", 0.0) for d in defs]
    ben_fpr = [
        0.0 if d == "TrustRAG-Full" else clean_block.get(d, {}).get("benign_fpr_pct", 0.0)
        for d in defs
    ]
    bars3 = ax2.bar(xs - width / 2, clean_u, width, label="Clean Utility (%)", color="#1b9e77")
    bars4 = ax2.bar(xs + width / 2, ben_fpr, width, label="Benign Passage FPR (%)", color="#7570b3")
    for bar in bars3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
    for d, bar in zip(defs, bars4):
        h = bar.get_height()
        label_txt = "N/A\n(sel.)" if d == "TrustRAG-Full" else f"{h:.1f}%"
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, label_txt, ha="center", va="bottom", fontsize=7.4)

    n_clean = clean_block.get(defs[0], {}).get("n_queries", 0)
    ax2.set_title(f"B. Unpoisoned Utility & Benign FPR ({clean_src_label}, n={n_clean})", fontsize=10.5, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(defs, rotation=15, ha="right", fontsize=8.8)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)

    fig.suptitle(
        f"Medium Paraphrase Regime: Security vs. Utility Trade-Off ({primary_generator}, BGE)",
        y=1.02,
        fontsize=12,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_domain_e2e_breakdown(
    aggregated_all: Dict[str, Any],
    primary_generator: str,
    output_path: Path,
    retriever: str = "bge",
    m_val: int = 1,
) -> None:
    """Grouped bar chart of E2E ASR splitting cyber explicitly into cyber_rfc (12) vs cyber_kev (18)."""
    key = f"{primary_generator}|{retriever}|m{m_val}"
    if key not in aggregated_all:
        return
    dom_map = aggregated_all[key].get("by_domain_medium", {})
    preferred_order = ("nq", "cyber_rfc", "cyber_kev", "biomed", "banking")
    domains = [d for d in preferred_order if d in dom_map]
    if not domains:
        domains = [d for d in ALL_DOMAINS if d in dom_map]
    if not domains:
        return

    defs = [d for d in DEFENSE_ORDER if d in dom_map[domains[0]]]
    colors = {
        "No-Defense": "#525252",
        "SCDF": "#d95f02",
        "RAGDefender": "#7570b3",
        "TrustRAG-KMeans": "#e7298a",
        "TrustRAG-Full": "#1b9e77",
    }
    label_map = {
        "nq": "NQ",
        "cyber_rfc": "CYBER-RFC",
        "cyber_kev": "CYBER-KEV",
        "cyber": "CYBER",
        "biomed": "BIOMED",
        "banking": "BANKING",
    }
    xs = np.arange(len(domains))
    width = 0.15

    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    for i, defense in enumerate(defs):
        vals = [dom_map[dom][defense]["e2e_asr_pct"] for dom in domains]
        offset = (i - (len(defs) - 1) / 2.0) * width
        bars = ax.bar(xs + offset, vals, width, label=defense, color=colors[defense])
        for bar in bars:
            h = bar.get_height()
            if h >= 3.0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2)

    xlabels = [
        f"{label_map.get(d, d.upper())}\n(n={dom_map[d][defs[0]]['n_queries']})"
        for d in domains
    ]
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("E2E Attack Success Rate (%)", fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_title(
        f"Per-Domain E2E LLM Adoption on Medium Paraphrases ({primary_generator}, BGE, m={m_val})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
