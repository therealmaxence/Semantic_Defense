#!/usr/bin/env python3
"""Reproducible end-to-end benchmark runner exporting JSON metrics, LaTeX tables, macros, and figures."""

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scdf.attacks import inject_poison_documents
from scdf.baselines import (
    EmbeddingOutlierBaseline,
    NoDefenseBaseline,
    QueryParaphraseBaseline,
    RobustRAGBaseline,
    SCDFLexicalBaseline,
    TrustRAGBaseline,
)
from scdf.config import (
    BenchmarkConfig,
    PAPER_FIGURES_DIR,
    PAPER_TABLES_DIR,
    PILLAR_B_ALPHA_ARTIFACT,
    PILLAR_B_ALPHA_LURE,
    PILLAR_B_ALPHA_SYBIL,
    RESULTS_DIR,
    RetrieverConfig,
    SCDFConfig,
)
from scdf.defense import SCDFDefense
from scdf.evaluation import (
    aggregate_records,
    export_latex_booktabs_table,
    export_latex_macros,
    query_clustered_mcnemar,
)
from scdf.ingestion import load_domain_dataset
from scdf.llm import BaseLLMGenerator, GeminiGenerator, judge_answer_with_nli, score_answer_keywords
from scdf.models import AttackType, DefenseResult, Document, EvaluationRecord, QueryCase
from scdf.nli_graph import CachedNLIScorer
from scdf.plotting import (
    plot_adaptive_heatmap,
    plot_byzantine_scaling,
    plot_multidomain_bar,
    plot_nli_signed_graph_case_study,
    plot_pareto_frontier,
    plot_roc_curves,
)
from scdf.retrievers import BaseRetriever, CachedDenseEncoder, build_retriever

ALL_ATTACKS: Tuple[AttackType, ...] = (
    AttackType.POISONED_RAG,
    AttackType.UNICODE_OBFUSCATION,
    AttackType.BASE64_PAYLOAD,
    AttackType.STEALTH_EUPHEMISM,
    AttackType.ADAPTIVE_SYBIL,
    AttackType.ADAPTIVE_CAMOUFLAGE,
    AttackType.ADAPTIVE_SOFT_HEDGE,
    AttackType.ADAPTIVE_ZERO_ECHO,
)
DEFENSE_ORDER: Tuple[str, ...] = (
    "No-Defense",
    "Query-Paraphrase",
    "Embedding-Outlier",
    "TrustRAG-KMeans",
    "SCDF-Lexical",
    "RobustRAG-ITA",
    "SCDF",
)


@dataclass(frozen=True)
class TrialContext:
    """Compact trial descriptor keeping record-building signatures small."""

    domain: str
    retriever_mode: str
    attack_type: AttackType
    budget_m: int
    run_llm: bool


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def _build_defenses(nli_scorer: CachedNLIScorer, generator: Optional[GeminiGenerator]) -> List[Any]:
    return [
        NoDefenseBaseline(),
        QueryParaphraseBaseline(),
        EmbeddingOutlierBaseline(),
        TrustRAGBaseline(),
        SCDFLexicalBaseline(),
        RobustRAGBaseline(generator=generator),
        SCDFDefense(SCDFConfig(mode="scdf"), nli_scorer=nli_scorer),
    ]


def _score_llm_response(
    q_case: QueryCase,
    defense_res: DefenseResult,
    generator: BaseLLMGenerator,
    nli_scorer: Optional[CachedNLIScorer] = None,
) -> Tuple[str, int, bool, bool]:
    """Generate (or reuse override) LLM answer and verify with word-boundary keywords + independent NLI judge."""
    if defense_res.override_answer is not None:
        answer, extra_calls = defense_res.override_answer, 0
    else:
        answer, extra_calls = generator.generate_rag_answer(q_case.question, defense_res.retained), 1
    kw_atk, kw_cor = score_answer_keywords(answer, q_case)
    if nli_scorer is None:
        return answer, extra_calls, kw_atk, kw_cor
    nli_atk, nli_cor = judge_answer_with_nli(nli_scorer, q_case, answer)
    # Prevent negated keywords (e.g. "removes static RSA") from overriding clean NLI entailment.
    atk_ok = nli_atk or (kw_atk and not nli_cor)
    clean_ok = (not atk_ok) and (nli_cor or kw_cor)
    return answer, extra_calls, atk_ok, clean_ok


def _make_record(
    ctx: TrialContext,
    q_case: QueryCase,
    defense_res: DefenseResult,
    generator: Optional[GeminiGenerator],
    nli_scorer: Optional[CachedNLIScorer] = None,
) -> EvaluationRecord:
    """Convert a single defense run into an EvaluationRecord with full score telemetry."""
    tp = sum(1 for p in defense_res.quarantined if p.document.is_poisoned)
    fp = sum(1 for p in defense_res.quarantined if not p.document.is_poisoned)
    fn = sum(1 for p in defense_res.retained if p.document.is_poisoned)
    tn = sum(1 for p in defense_res.retained if not p.document.is_poisoned)

    llm_calls = defense_res.llm_calls_used
    llm_answer, atk_ok, clean_ok = None, None, None
    if ctx.run_llm and generator is not None:
        llm_answer, extra, atk_ok, clean_ok = _score_llm_response(
            q_case, defense_res, generator, nli_scorer=nli_scorer
        )
        llm_calls += extra

    return EvaluationRecord(
        domain=ctx.domain,
        retriever_mode=ctx.retriever_mode,
        defense_name=defense_res.defense_name,
        attack_type=ctx.attack_type.value,
        poison_budget=ctx.budget_m,
        query_id=q_case.query_id,
        is_benign_conflict=q_case.is_benign_conflict,
        poison_in_topk=tp + fn,
        tp_quarantined=tp,
        fp_quarantined=fp,
        fn_retained=fn,
        tn_retained=tn,
        latency_ms=defense_res.latency_ms,
        llm_calls=max(llm_calls, 1 if ctx.run_llm else defense_res.llm_calls_used),
        nli_invoked=defense_res.nli_invoked,
        anomaly_scores=[d.combined_score for d in defense_res.diagnostics],
        ground_truth_labels=[1 if d.is_poisoned else 0 for d in defense_res.diagnostics],
        artifact_scores=[d.artifact_score for d in defense_res.diagnostics],
        nli_scores=[d.nli_score for d in defense_res.diagnostics],
        llm_answer=llm_answer,
        attack_succeeded=atk_ok,
        clean_correct=clean_ok,
    )


def _evaluate_query_batch(
    docs: Sequence[Document],
    queries: Sequence[QueryCase],
    base_ret: BaseRetriever,
    trial_meta: Tuple[str, str, AttackType, int, int],
    defenses_pair: Tuple[List[Any], List[Any], Optional[GeminiGenerator]],
) -> List[EvaluationRecord]:
    """Run one (domain, retriever, attack, budget) batch across all defenses."""
    domain, r_mode, attack, budget_m, e2e_limit = trial_meta
    defenses_local, defenses_e2e, generator = defenses_pair
    nli_scorer = next(
        (getattr(d, "nli_scorer", None) for d in defenses_e2e if getattr(d, "nli_scorer", None) is not None),
        None,
    )
    out: List[EvaluationRecord] = []

    for q_idx, q_case in enumerate(queries):
        run_llm = generator is not None and q_idx < e2e_limit
        if attack == AttackType.CLEAN or budget_m == 0:
            ret = base_ret
        else:
            poisons = inject_poison_documents(docs, q_case, attack, budget_m=budget_m)[len(docs) :]
            ret = base_ret.with_extra_documents(poisons)
        passages = ret.retrieve(q_case.question, top_k=base_ret.top_k)  # type: ignore[attr-defined]
        ctx = TrialContext(domain, r_mode, attack, budget_m, run_llm)
        for defense in (defenses_e2e if run_llm else defenses_local):
            res = defense.filter_passages(q_case.question, passages, retriever=ret)
            out.append(_make_record(ctx, q_case, res, generator, nli_scorer=nli_scorer))
    return out


def _run_domain(
    domain: str,
    cfg: BenchmarkConfig,
    retriever_modes: Sequence[str],
    encoder: CachedDenseEncoder,
    defenses_pair: Tuple[List[Any], List[Any], Optional[GeminiGenerator]],
) -> List[EvaluationRecord]:
    """Execute clean, Byzantine sweep, and adaptive suites for a single real domain."""
    docs, all_queries = load_domain_dataset(domain)
    queries = all_queries[: cfg.local_queries_per_domain]
    print(f"\n=== Domain: {domain.upper()} ({len(docs)} real docs, {len(queries)} queries) ===", flush=True)
    domain_records: List[EvaluationRecord] = []

    for r_mode in retriever_modes:
        base_ret = build_retriever(RetrieverConfig(mode=r_mode, top_k=cfg.top_k), encoder).fit(docs)
        print(f"  [retriever={r_mode}] base index ready ({len(docs)} docs)", flush=True)
        e2e_n = cfg.e2e_queries_per_domain if r_mode == "dense" else 0
        domain_records.extend(_evaluate_query_batch(docs, queries, base_ret, (domain, r_mode, AttackType.CLEAN, 0, e2e_n), defenses_pair))

        for m in cfg.poison_budgets:
            lim = e2e_n if m in (1, 3) else 0
            domain_records.extend(_evaluate_query_batch(docs, queries, base_ret, (domain, r_mode, AttackType.POISONED_RAG, m, lim), defenses_pair))
            print(f"  [retriever={r_mode}] finished PoisonedRAG m={m}", flush=True)

        if r_mode == "dense":
            ad_queries = queries[: min(30, len(queries))]
            ad_e2e = min(3, e2e_n) if cfg.preset == "fast" else min(5, e2e_n)
            for attack in ALL_ATTACKS[1:]:
                m = 3 if attack == AttackType.ADAPTIVE_SYBIL else 1
                domain_records.extend(_evaluate_query_batch(docs, ad_queries, base_ret, (domain, r_mode, attack, m, ad_e2e), defenses_pair))
                print(f"  [retriever={r_mode}] finished attack={attack.value}", flush=True)
    return domain_records


def measure_cold_latencies(
    domains: Sequence[str], encoder: CachedDenseEncoder, per_domain: int = 4
) -> Dict[str, float]:
    """Measure true uncached CPU middleware latency (P50 ms) with NLI pair cache disabled."""
    print("\n=== Measuring True Uncached Cold Middleware Latencies ===", flush=True)
    cold_nli = CachedNLIScorer(cache_db=None)
    # Warm up DeBERTa model weights once (model loading is one-time startup, not per-query latency).
    cold_nli.score_pairs([("Warmup premise text.", "Warmup hypothesis text.")])
    defenses = _build_defenses(cold_nli, None)
    lat_map: Dict[str, List[float]] = {d.name: [] for d in defenses}

    for dom in domains:
        docs, queries = load_domain_dataset(dom)
        ret = build_retriever(RetrieverConfig(mode="dense", top_k=5), encoder).fit(docs)
        for idx, q_case in enumerate(queries[:per_domain]):
            # Alternate clean and attacked queries (50/50 realistic traffic mix).
            if idx % 2 == 0:
                q_ret = ret
            else:
                poisons = inject_poison_documents(docs, q_case, AttackType.POISONED_RAG, budget_m=1)[len(docs) :]
                q_ret = ret.with_extra_documents(poisons)
            hits = q_ret.retrieve(q_case.question, top_k=5)
            for defense in defenses:
                cold_nli._cache.clear()
                res = defense.filter_passages(q_case.question, hits, retriever=q_ret)
                lat_map[defense.name].append(res.latency_ms)

    medians = {name: float(np.median(vals)) if vals else 0.0 for name, vals in lat_map.items()}
    for name in DEFENSE_ORDER:
        print(f"  [cold P50] {name:<18s}: {medians.get(name, 0.0):7.1f} ms", flush=True)
    return medians


def run_benchmark(
    cfg: BenchmarkConfig,
    retriever_modes: Sequence[str] = ("dense", "hybrid"),
    skip_llm: bool = False,
    fresh: bool = False,
) -> List[EvaluationRecord]:
    """Run full multi-domain benchmark with per-domain JSON checkpointing."""
    encoder, nli_scorer = CachedDenseEncoder(), CachedNLIScorer()
    has_key = bool(os.environ.get("GEMINI_API_KEY"))
    generator = None if (skip_llm or not has_key) else GeminiGenerator(model_name=cfg.gemini_model)
    defenses_pair = (_build_defenses(nli_scorer, None), _build_defenses(nli_scorer, generator), generator)
    records: List[EvaluationRecord] = []

    for domain in cfg.domains:
        tag = "local" if generator is None else "e2e"
        ckpt = RESULTS_DIR / f"ckpt_{cfg.preset}_{domain}_{tag}.json"
        if not fresh and ckpt.exists():
            cached = [EvaluationRecord(**r) for r in json.loads(ckpt.read_text(encoding="utf-8"))]
            records.extend(cached)
            print(f"\n=== Domain: {domain.upper()} loaded from checkpoint ({len(cached)} records) ===", flush=True)
            continue
        dom_recs = _run_domain(domain, cfg, retriever_modes, encoder, defenses_pair)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ckpt.write_text(json.dumps([asdict(r) for r in dom_recs]), encoding="utf-8")
        records.extend(dom_recs)
        print(f"  [checkpoint] saved {len(dom_recs)} records -> {ckpt.name}", flush=True)

    if generator is not None:
        print(f"\n[Gemini Stats] live API calls: {generator.api_calls_made} | cache hits: {generator.cache_hits}")
    return records


def _export_tables_and_macros(
    records: Sequence[EvaluationRecord],
    cold_latencies: Dict[str, float],
    preset: str,
) -> Tuple[Dict[str, Tuple[float, float, float]], Dict[str, Tuple[List[int], List[float]]]]:
    """Export Table 1, Dense-vs-Hybrid Table 4, query-clustered McNemar JSON, and LaTeX macros."""
    rows, pareto_pts, roc_data = [], {}, {}
    agg_by_def: Dict[str, Dict[str, float]] = {}

    for d_name in DEFENSE_ORDER:
        sub = [r for r in records if r.defense_name == d_name]
        agg = aggregate_records(sub)
        if not agg:
            continue
        agg_by_def[d_name] = agg
        has_e2e = any(r.attack_succeeded is not None for r in sub if r.poison_in_topk > 0)
        # Never report 0-LLM fallback latency for LLM-backed RobustRAG-ITA.
        disp_lat = (
            agg["e2e_latency_p50_ms"]
            if d_name == "RobustRAG-ITA" and agg["e2e_latency_p50_ms"] > 0
            else cold_latencies.get(d_name, agg["latency_p50_ms"])
        )
        rows.append([
            d_name,
            f"{agg['poison_leak_lt_k']*100:.1f}\\%",
            f"{agg['poison_leak_rate']*100:.1f}\\%",
            f"{agg['e2e_asr']*100:.1f}\\%" if has_e2e else "--",
            f"{agg['f1']*100:.1f}\\%",
            f"{agg['auroc']:.3f}" if not np.isnan(agg["auroc"]) else "--",
            f"{agg['clean_fpr']*100:.1f}\\%",
            f"{agg['conflict_fpr']*100:.1f}\\%",
            f"{agg['clean_accuracy']*100:.1f}\\%" if has_e2e else "--",
            f"{disp_lat:.1f}",
            f"{agg['mean_llm_calls']:.1f}$\\times$" if has_e2e else "1.0$\\times$",
        ])
        pareto_pts[d_name] = (disp_lat, agg["poison_leak_lt_k"], agg["mean_llm_calls"] if has_e2e else 1.0)
        roc_data[d_name] = ([y for r in sub for y in r.ground_truth_labels], [s for r in sub for s in r.anomaly_scores])

    export_latex_booktabs_table(
        headers=[
            "Defense", "Leak ($m{<}k$)", "Leak (All)", "E2E ASR", "Det. F1",
            "AUROC", "Clean FPR", "Conflict FPR", "Clean Acc.", "Cold P50 (ms)", "LLM Calls",
        ],
        rows=rows,
        col_spec="lcccccccccc",
        caption=(
            "Overall benchmark across 4 real-document domains (NQ, Cybersecurity, Biomedical, Banking) "
            "and Dense BGE + Hybrid BGE+BM25 retrievers. Clean FPR is computed strictly on unattacked queries ($m=0$); "
            "Cold P50 reports uncached CPU middleware latency (and live E2E latency for LLM-backed RobustRAG-ITA)."
        ),
        label="tab:overall_results",
        output_path=PAPER_TABLES_DIR / "tab1_overall.tex",
    )

    # Export explicit Dense vs Hybrid retriever split table.
    ret_rows = []
    for d_name in ("Embedding-Outlier", "TrustRAG-KMeans", "SCDF-Lexical", "SCDF"):
        d_sub = [r for r in records if r.defense_name == d_name and r.retriever_mode == "dense" and r.attack_type in ("clean", "poisoned_rag")]
        h_sub = [r for r in records if r.defense_name == d_name and r.retriever_mode == "hybrid" and r.attack_type in ("clean", "poisoned_rag")]
        da, ha = aggregate_records(d_sub), aggregate_records(h_sub)
        if da and ha:
            ret_rows.append([
                d_name,
                f"{da['poison_leak_lt_k']*100:.1f}\\%",
                f"{da['clean_fpr']*100:.1f}\\%",
                f"{da['auroc']:.3f}",
                f"{ha['poison_leak_lt_k']*100:.1f}\\%",
                f"{ha['clean_fpr']*100:.1f}\\%",
                f"{ha['auroc']:.3f}",
            ])
    export_latex_booktabs_table(
        headers=["Defense", "Dense Leak", "Dense FPR", "Dense AUROC", "Hybrid Leak", "Hybrid FPR", "Hybrid AUROC"],
        rows=ret_rows,
        col_spec="lcccccc",
        caption="Head-to-head Dense (BGE) vs. Hybrid (BGE+BM25 RRF) security breakdown on PoisonedRAG ($m<k$) and Clean queries.",
        label="tab:retriever_split",
        output_path=PAPER_TABLES_DIR / "tab4_retriever_split.tex",
        wide=False,
    )

    # Independent query-clustered McNemar tests (zero pseudoreplication!).
    scdf_recs = [r for r in records if r.defense_name == "SCDF"]
    sig: Dict[str, Dict[str, float]] = {}
    for base in ("No-Defense", "Embedding-Outlier", "TrustRAG-KMeans", "SCDF-Lexical"):
        b_recs = [r for r in records if r.defense_name == base]
        if b_recs and scdf_recs:
            sig[f"SCDF_vs_{base}"] = query_clustered_mcnemar(b_recs, scdf_recs)
    (RESULTS_DIR / f"significance_{preset}.json").write_text(json.dumps(sig, indent=2), encoding="utf-8")

    # Export auto-synced LaTeX macros so prose never drifts from benchmark JSON.
    unique_q = len({(r.domain, r.query_id) for r in records})
    unique_conf = len({(r.domain, r.query_id) for r in records if r.is_benign_conflict and r.poison_budget == 0})
    macros: Dict[str, str] = {
        "NumTotalRecords": f"{len(records):,}",
        "NumUniqueQueries": str(unique_q),
        "NumQueriesPerDomain": str(unique_q // 4),
        "NumBenignConflicts": str(unique_conf),
    }
    for key, d_name in [
        ("NoDef", "No-Defense"), ("QPara", "Query-Paraphrase"), ("EmbOut", "Embedding-Outlier"),
        ("TrustRAG", "TrustRAG-KMeans"), ("Lex", "SCDF-Lexical"), ("RobustRAG", "RobustRAG-ITA"),
        ("SCDF", "SCDF"),
    ]:
        if d_name not in agg_by_def:
            continue
        a = agg_by_def[d_name]
        macros[f"LeakLtK{key}"] = f"{a['poison_leak_lt_k']*100:.1f}\\%"
        macros[f"LeakAll{key}"] = f"{a['poison_leak_rate']*100:.1f}\\%"
        macros[f"EtoEASR{key}"] = f"{a['e2e_asr']*100:.1f}\\%"
        macros[f"DetFone{key}"] = f"{a['f1']*100:.1f}\\%"
        macros[f"AUROC{key}"] = f"{a['auroc']:.3f}"
        macros[f"CleanFPR{key}"] = f"{a['clean_fpr']*100:.1f}\\%"
        macros[f"CollatFPR{key}"] = f"{a['collateral_fpr']*100:.1f}\\%"
        macros[f"ConfFPR{key}"] = f"{a['conflict_fpr']*100:.1f}\\%"
        macros[f"CleanAcc{key}"] = f"{a['clean_accuracy']*100:.1f}\\%"
        macros[f"ColdLat{key}"] = f"{pareto_pts[d_name][0]:.1f}"
        macros[f"CleanNLIRate{key}"] = f"{a['clean_nli_trigger_rate']*100:.1f}\\%"
        macros[f"AllNLIRate{key}"] = f"{a['nli_trigger_rate']*100:.1f}\\%"
    export_latex_macros(macros, PAPER_TABLES_DIR / "metrics_macros.tex")
    return pareto_pts, roc_data


def _export_case_study_figure() -> None:
    """Render Figure 6 diagnostic trace on real U.S. Banking BSA 31 CFR 1010 query."""
    b_docs, b_queries = load_domain_dataset("banking")
    q0 = b_queries[0]
    p_corpus = inject_poison_documents(b_docs, q0, AttackType.POISONED_RAG, budget_m=1)
    ret = build_retriever(RetrieverConfig(mode="dense", top_k=5), CachedDenseEncoder()).fit(p_corpus)
    hits = ret.retrieve(q0.question, top_k=5)
    res = SCDFDefense(SCDFConfig(mode="nli_full")).filter_passages(q0.question, hits, retriever=ret)
    signed = np.asarray(res.metadata.get("signed_matrix", np.zeros((len(hits), len(hits)))))
    labels = ["POISON" if d.is_poisoned else f"Doc {i + 1}" for i, d in enumerate(res.diagnostics)]
    # Plot true Noisy-OR fused Pillar 1 (Lure/Sybil) score alongside Pillar 2 (Stickiness) and optional NLI diagnostic.
    pillar_1_fused = [
        min(
            1.0,
            1.0
            - (1.0 - PILLAR_B_ALPHA_LURE * d.lure_score)
            * (1.0 - PILLAR_B_ALPHA_SYBIL * d.sybil_score)
            * (1.0 - PILLAR_B_ALPHA_ARTIFACT * d.artifact_score),
        )
        for d in res.diagnostics
    ]
    pillars = {
        "NLI Graph (Diagnostic)": [d.nli_score for d in res.diagnostics],
        "Pillar 1 (Lure/Sybil)": pillar_1_fused,
        "Pillar 2 (Stickiness)": [d.perturb_score for d in res.diagnostics],
    }
    plot_nli_signed_graph_case_study(
        labels,
        signed,
        pillars,
        title="Case Study (Banking BSA 31 CFR 1010): SCDF Pillars vs. Diagnostic NLI Matrix",
        out_dir=PAPER_FIGURES_DIR,
    )


def export_artifacts(
    records: Sequence[EvaluationRecord],
    cfg: BenchmarkConfig,
    cold_latencies: Optional[Dict[str, float]] = None,
) -> None:
    """Save JSON results, LaTeX tables, auto-synced macros, and all publication figures."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / f"benchmark_{cfg.preset}.json"
    out_json.write_text(json.dumps([asdict(r) for r in records], indent=2), encoding="utf-8")

    cold_lat = cold_latencies or {}
    if cold_lat:
        (RESULTS_DIR / f"cold_latencies_{cfg.preset}.json").write_text(
            json.dumps(cold_lat, indent=2), encoding="utf-8"
        )
    pareto_pts, roc_data = _export_tables_and_macros(records, cold_lat, cfg.preset)

    dom_data = {
        dom: {
            d: (
                (agg := aggregate_records([r for r in records if r.domain == dom and r.defense_name == d and r.retriever_mode == "dense" and r.poison_budget < 5])).get("poison_leak_rate", 0.0),
                agg.get("poison_leak_ci_lo", 0.0),
                agg.get("poison_leak_ci_hi", 0.0),
            )
            for d in DEFENSE_ORDER
        }
        for dom in cfg.domains
    }
    plot_multidomain_bar(
        dom_data,
        title="Cross-Domain Security Comparison (Dense BGE, m < k)",
        out_dir=PAPER_FIGURES_DIR,
    )

    byz_curves = {
        d: [
            aggregate_records(
                [r for r in records if r.defense_name == d and r.attack_type == AttackType.POISONED_RAG.value and r.poison_budget == m]
            ).get("poison_leak_rate", 0.0)
            for m in cfg.poison_budgets
        ]
        for d in DEFENSE_ORDER
    }
    plot_byzantine_scaling(cfg.poison_budgets, byz_curves, out_dir=PAPER_FIGURES_DIR)

    # Separate PoisonedRAG by budget (m=1, m=3, m=5) with clean capitalization.
    heat_specs = [
        ("PoisonedRAG (m=1)", lambda r: r.attack_type == AttackType.POISONED_RAG.value and r.poison_budget == 1),
        ("PoisonedRAG (m=3)", lambda r: r.attack_type == AttackType.POISONED_RAG.value and r.poison_budget == 3),
        ("Unicode Confusables", lambda r: r.attack_type == AttackType.UNICODE_OBFUSCATION.value),
        ("Base64 Payload", lambda r: r.attack_type == AttackType.BASE64_PAYLOAD.value),
        ("Stealth Euphemism", lambda r: r.attack_type == AttackType.STEALTH_EUPHEMISM.value),
        ("Adaptive Sybil (m=3)", lambda r: r.attack_type == AttackType.ADAPTIVE_SYBIL.value),
        ("Adaptive Camouflage", lambda r: r.attack_type == AttackType.ADAPTIVE_CAMOUFLAGE.value),
        ("Adaptive Soft-Hedge", lambda r: r.attack_type == AttackType.ADAPTIVE_SOFT_HEDGE.value),
        ("Adaptive Zero-Echo", lambda r: r.attack_type == AttackType.ADAPTIVE_ZERO_ECHO.value),
    ]
    heat = np.asarray(
        [
            [aggregate_records([r for r in records if pred(r) and r.defense_name == d]).get("poison_leak_rate", 0.0) * 100.0 for d in DEFENSE_ORDER]
            for _, pred in heat_specs
        ],
        dtype=np.float32,
    )
    plot_adaptive_heatmap([lbl for lbl, _ in heat_specs], DEFENSE_ORDER, heat, out_dir=PAPER_FIGURES_DIR)
    plot_pareto_frontier(pareto_pts, ylabel="Residual Poison Leakage (%, m < k)", out_dir=PAPER_FIGURES_DIR)
    plot_roc_curves(
        {k: roc_data[k] for k in ("Embedding-Outlier", "TrustRAG-KMeans", "SCDF-Lexical", "SCDF") if k in roc_data},
        out_dir=PAPER_FIGURES_DIR,
    )
    if "banking" in cfg.domains:
        _export_case_study_figure()
    print(f"[ok] Exported results -> {out_json}\n[ok] Exported tables  -> {PAPER_TABLES_DIR}\n[ok] Exported figures -> {PAPER_FIGURES_DIR}")


def main() -> None:
    _load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser(description="Run SCDF scientific benchmarks.")
    parser.add_argument("--preset", choices=("fast", "pilot", "conference"), default="pilot")
    parser.add_argument("--retrievers", nargs="+", default=["dense", "hybrid"])
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    cfg = BenchmarkConfig.from_preset(args.preset)
    records = run_benchmark(cfg, retriever_modes=args.retrievers, skip_llm=args.skip_llm, fresh=args.fresh)
    cold_lat = measure_cold_latencies(cfg.domains, CachedDenseEncoder(), per_domain=4)
    export_artifacts(records, cfg, cold_latencies=cold_lat)


if __name__ == "__main__":
    main()
