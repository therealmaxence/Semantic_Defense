#!/usr/bin/env python3
"""Download and preprocess all 4 real-document corpora (NQ, Cyber, Biomed, Banking)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scdf.config import ALL_DOMAINS
from scdf.ingestion import ingest_all_domains


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real SCDF v2 benchmark corpora.")
    parser.add_argument("--domains", nargs="+", default=list(ALL_DOMAINS))
    parser.add_argument("--max-docs", type=int, default=800)
    parser.add_argument("--max-queries", type=int, default=100)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    summary = ingest_all_domains(
        domains=args.domains,
        max_docs_per_domain=args.max_docs,
        max_queries_per_domain=args.max_queries,
        force=args.force,
    )
    for dom, (n_docs, n_q) in summary.items():
        print(f"[ok] {dom:<10s} -> {n_docs:4d} real passages | {n_q:3d} grounded queries")


if __name__ == "__main__":
    main()
