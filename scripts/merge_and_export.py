#!/usr/bin/env python3
"""Merge latest 8-attack local checkpoints with cached live Gemini E2E evaluations and export artifacts."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_benchmarks import DEFENSE_ORDER, export_artifacts
from scdf.config import BenchmarkConfig, RESULTS_DIR
from scdf.evaluation import aggregate_records
from scdf.models import EvaluationRecord


def _record_key(rec: EvaluationRecord) -> Tuple[str, str, str, str, int, str]:
    return (rec.domain, rec.retriever_mode, rec.defense_name, rec.attack_type, rec.poison_budget, rec.query_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge per-domain checkpoints and export artifacts.")
    parser.add_argument("--preset", choices=("fast", "pilot", "conference"), default="pilot")
    args = parser.parse_args()

    cfg = BenchmarkConfig.from_preset(args.preset)
    records: List[EvaluationRecord] = []
    for dom in cfg.domains:
        e2e_path = RESULTS_DIR / f"ckpt_{cfg.preset}_{dom}_e2e.json"
        loc_path = RESULTS_DIR / f"ckpt_{cfg.preset}_{dom}_local.json"

        loc_recs = [EvaluationRecord(**r) for r in json.loads(loc_path.read_text(encoding="utf-8"))] if loc_path.exists() else []
        e2e_recs = [EvaluationRecord(**r) for r in json.loads(e2e_path.read_text(encoding="utf-8"))] if e2e_path.exists() else []

        # Prefer whichever checkpoint has the full attack suite, and carry over cached live LLM fields.
        if len(e2e_recs) >= len(loc_recs) and e2e_recs:
            chosen = e2e_recs
            src_label = e2e_path.name
        else:
            e2e_map: Dict[Tuple[str, str, str, str, int, str], EvaluationRecord] = {
                _record_key(r): r for r in e2e_recs if r.llm_answer is not None
            }
            for rec in loc_recs:
                prev = e2e_map.get(_record_key(rec))
                if prev is not None and prev.fn_retained == rec.fn_retained and prev.tn_retained == rec.tn_retained:
                    rec.llm_answer = prev.llm_answer
                    rec.attack_succeeded = prev.attack_succeeded
                    rec.clean_correct = prev.clean_correct
                    rec.llm_calls = prev.llm_calls
            chosen = loc_recs
            src_label = f"{loc_path.name} (+cached E2E)" if e2e_recs else loc_path.name

        records.extend(chosen)
        print(f"[merge] {dom:<8s} <- {src_label} ({len(chosen)} records)")

    cold_path = RESULTS_DIR / f"cold_latencies_{cfg.preset}.json"
    cold_lat = json.loads(cold_path.read_text(encoding="utf-8")) if cold_path.exists() else None
    export_artifacts(records, cfg, cold_latencies=cold_lat)

    print(f"\n{'Defense':<18} | {'Leak<k':>6} | {'E2E ASR':>7} | {'CleanAcc':>8} | {'F1%':>6} | {'AUROC':>6} | {'ClnFPR':>6} | {'LLM':>5}")
    print("-" * 85)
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
