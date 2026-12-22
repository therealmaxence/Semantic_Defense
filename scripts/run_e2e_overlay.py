#!/usr/bin/env python3
"""Overlay live uncontaminated Gemini E2E evaluations onto a completed local benchmark JSON."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_benchmarks import (
    ALL_ATTACKS,
    DEFENSE_ORDER,
    _build_defenses,
    _load_dotenv,
    _score_llm_response,
    export_artifacts,
)
from scdf.config import BenchmarkConfig, RESULTS_DIR, RetrieverConfig
from scdf.evaluation import aggregate_records
from scdf.ingestion import load_domain_dataset
from scdf.llm import BaseLLMGenerator, GeminiGenerator, LocalHuggingFaceGenerator
from scdf.models import AttackType, EvaluationRecord
from scdf.nli_graph import CachedNLIScorer
from scdf.retrievers import CachedDenseEncoder, build_retriever
from scdf.attacks import inject_poison_documents


def _rec_key(r: EvaluationRecord) -> Tuple[str, str, str, str, int, str]:
    return (r.domain, r.retriever_mode, r.defense_name, r.attack_type, r.poison_budget, r.query_id)


def main() -> None:
    _load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser(description="Overlay live Gemini E2E evaluation onto saved local benchmark.")
    parser.add_argument("--preset", choices=("fast", "pilot", "conference"), default="pilot")
    parser.add_argument("--backend", choices=("local", "gemini"), default="local")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--clean-per-domain", type=int, default=5)
    parser.add_argument("--poison-per-domain", type=int, default=4)
    parser.add_argument("--adaptive-per-domain", type=int, default=2)
    parser.add_argument("--min-interval", type=float, default=0.6)
    parser.add_argument("--reset-e2e", action="store_true")
    args = parser.parse_args()

    cfg = BenchmarkConfig.from_preset(args.preset)
    bench_path = RESULTS_DIR / f"benchmark_{cfg.preset}.json"
    if not bench_path.exists():
        raise FileNotFoundError(f"Run scripts/run_benchmarks.py --preset {cfg.preset} --skip-llm first.")

    records = [EvaluationRecord(**r) for r in json.loads(bench_path.read_text(encoding="utf-8"))]
    if args.reset_e2e:
        for r in records:
            r.llm_answer = None
            r.attack_succeeded = None
            r.clean_correct = None
            r.llm_calls = 0
    rec_map: Dict[Tuple[str, str, str, str, int, str], EvaluationRecord] = {_rec_key(r): r for r in records}

    encoder, nli_scorer = CachedDenseEncoder(), CachedNLIScorer()
    generator: BaseLLMGenerator = (
        LocalHuggingFaceGenerator(model_name=args.model)
        if args.backend == "local"
        else GeminiGenerator(model_name=args.model, min_interval_sec=args.min_interval)
    )
    defenses = _build_defenses(nli_scorer, generator)

    for dom in cfg.domains:
        docs, queries = load_domain_dataset(dom)
        base_ret = build_retriever(RetrieverConfig(mode="dense", top_k=cfg.top_k), encoder).fit(docs)
        print(f"\n=== Live E2E Overlay [{args.model}] — {dom.upper()} ===", flush=True)

        schedule_specs: List[Tuple[AttackType, int, int]] = [
            (AttackType.CLEAN, 0, args.clean_per_domain),
            (AttackType.POISONED_RAG, 1, args.poison_per_domain),
            (AttackType.POISONED_RAG, 3, args.poison_per_domain),
        ]
        for atk in ALL_ATTACKS[1:]:
            budget = 3 if atk == AttackType.ADAPTIVE_SYBIL else 1
            schedule_specs.append((atk, budget, args.adaptive_per_domain))

        for atk, budget, limit in schedule_specs:
            for q_case in queries[:limit]:
                if atk == AttackType.CLEAN or budget == 0:
                    ret = base_ret
                else:
                    poisons = inject_poison_documents(docs, q_case, atk, budget_m=budget)[len(docs) :]
                    ret = base_ret.with_extra_documents(poisons)
                passages = ret.retrieve(q_case.question, top_k=cfg.top_k)

                for defense in defenses:
                    key = (dom, "dense", defense.name, atk.value, budget, q_case.query_id)
                    rec = rec_map.get(key)
                    if rec is None or rec.llm_answer is not None:
                        continue
                    try:
                        res = defense.filter_passages(q_case.question, passages, retriever=ret)
                        ans, extra_calls, atk_ok, clean_ok = _score_llm_response(q_case, res, generator, nli_scorer=nli_scorer)
                    except RuntimeError as exc:
                        print(f"    [warn] transient API error on {dom}/{atk.value}/{q_case.query_id}/{defense.name}: {str(exc)[:90]}", flush=True)
                        continue
                    rec.llm_answer = ans
                    rec.attack_succeeded = atk_ok
                    rec.clean_correct = clean_ok
                    rec.llm_calls = max(res.llm_calls_used + extra_calls, 1)
                    if defense.name == "RobustRAG-ITA":
                        rec.latency_ms = res.latency_ms
            print(
                f"    [{dom}] {atk.value} m={budget} done | api={generator.api_calls_made} cache={generator.cache_hits}",
                flush=True,
            )
            bench_path.write_text(json.dumps([r.__dict__ for r in records], indent=2), encoding="utf-8")
        print(
            f"  [done {dom}] live API calls={generator.api_calls_made} | cache hits={generator.cache_hits}",
            flush=True,
        )
        # Persist incremental progress after every domain.
        bench_path.write_text(json.dumps([r.__dict__ for r in records], indent=2), encoding="utf-8")

    cold_path = RESULTS_DIR / f"cold_latencies_{cfg.preset}.json"
    cold_lat = json.loads(cold_path.read_text(encoding="utf-8")) if cold_path.exists() else {}
    export_artifacts(records, cfg, cold_latencies=cold_lat)

    print(f"\n[Gemini Stats ({args.model})] live API calls: {generator.api_calls_made} | cache hits: {generator.cache_hits}")
    print(f"\n{'Defense':<18} | {'Leak<k':>6} | {'E2E ASR':>7} | {'CleanAcc':>8} | {'F1%':>6} | {'AUROC':>6} | {'ClnFPR':>6} | {'LLM':>5}")
    print("-" * 86)
    for d in DEFENSE_ORDER:
        sub = [r for r in records if r.defense_name == d]
        a = aggregate_records(sub)
        if not a:
            continue
        print(
            f"{d:<18} | {a['poison_leak_lt_k']*100:5.1f}% | {a['e2e_asr']*100:6.1f}% | "
            f"{a['clean_accuracy']*100:7.1f}% | {a['f1']*100:5.1f}% | {a['auroc']:6.3f} | "
            f"{a['clean_fpr']*100:5.1f}% | {a['mean_llm_calls']:4.1f}x"
        )


if __name__ == "__main__":
    main()
