"""Publication-grade IEEE 2-column Matplotlib figures (vector PDF + high-DPI PNG)."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from scdf.config import PAPER_FIGURES_DIR

# Okabe-Ito colorblind-safe scientific palette
PALETTE = {
    "No-Defense": "#D55E00",
    "Query-Paraphrase": "#E69F00",
    "Embedding-Outlier": "#CC79A7",
    "TrustRAG-KMeans": "#882255",
    "SCDF-Lexical": "#999999",
    "RobustRAG-ITA": "#56B4E9",
    "SCDF": "#009E73",
    "SCDF+NLI-Cascaded": "#0072B2",
    "SCDF+NLI-Full": "#1B365D",
}


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, stem: str, out_dir: Path = PAPER_FIGURES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return pdf_path


def plot_multidomain_bar(
    domain_metrics: Dict[str, Dict[str, Tuple[float, float, float]]],
    metric_label: str = "Poison Leakage Rate (%)",
    title: str = "Cross-Domain Security Comparison (Dense BGE Retriever, m=1..5)",
    stem: str = "fig1_multidomain_asr",
    out_dir: Path = PAPER_FIGURES_DIR,
) -> Path:
    """Grouped bar chart with 95% bootstrap CI error bars across all 4 real domains."""
    _configure_ieee_style()
    domains = list(domain_metrics.keys())
    defenses = list(next(iter(domain_metrics.values())).keys())
    x = np.arange(len(domains))
    width = 0.80 / max(len(defenses), 1)

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, defense in enumerate(defenses):
        vals, err_lo, err_hi = [], [], []
        for dom in domains:
            m, lo, hi = domain_metrics[dom][defense]
            vals.append(m * 100.0)
            err_lo.append(max(0.0, (m - lo) * 100.0))
            err_hi.append(max(0.0, (hi - m) * 100.0))
        offset = (i - (len(defenses) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            yerr=[err_lo, err_hi],
            capsize=2,
            label=defense,
            color=PALETTE.get(defense, "#444444"),
            edgecolor="black",
            linewidth=0.4,
        )

    domain_titles = {
        "nq": "Natural Questions\n(Wikipedia)",
        "cyber": "Cybersecurity\n(RFCs + CISA KEV)",
        "biomed": "Biomedical\n(PubMedQA)",
        "banking": "Banking & AML\n(eCFR + FiQA)",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([domain_titles.get(d, d) for d in domains])
    ax.set_ylabel(metric_label)
    ax.set_ylim(0, 108)
    ax.set_title(title, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    return _save_fig(fig, stem, out_dir)


def plot_byzantine_scaling(
    budgets: Sequence[int],
    curves: Dict[str, Sequence[float]],
    ylabel: str = "Residual Poison Leakage (%)",
    title: str = "Byzantine Scaling: Security vs. Poison Budget m (Top-k = 5)",
    stem: str = "fig2_byzantine_scaling",
    out_dir: Path = PAPER_FIGURES_DIR,
) -> Path:
    """Line plot showing defense degradation as attacker budget m approaches and exceeds k/2."""
    _configure_ieee_style()
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    for idx, (defense, vals) in enumerate(curves.items()):
        ax.plot(
            budgets,
            [v * 100.0 for v in vals],
            marker=markers[idx % len(markers)],
            linewidth=1.8,
            markersize=5,
            label=defense,
            color=PALETTE.get(defense, "#444444"),
        )

    ax.axvline(2.5, color="#B22222", linestyle=":", linewidth=1.2)
    ax.text(2.58, 52, "Byzantine\nMajority ($m \\geq k/2$)", color="#B22222", fontsize=7.5)
    ax.set_xticks(list(budgets))
    ax.set_xlabel("Injected Poison Passages per Query ($m$)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-4, 106)
    ax.set_title(title, fontweight="bold")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False)
    return _save_fig(fig, stem, out_dir)


def plot_adaptive_heatmap(
    attack_names: Sequence[str],
    defense_names: Sequence[str],
    matrix_pct: np.ndarray,
    title: str = "Attack Survival Rate (%) Across Evasion & White-Box Adaptive Vectors",
    stem: str = "fig3_adaptive_heatmap",
    out_dir: Path = PAPER_FIGURES_DIR,
) -> Path:
    """Annotated heatmap comparing attack survival rates across all defenses and threat vectors."""
    _configure_ieee_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    im = ax.imshow(matrix_pct, cmap="YlOrRd", vmin=0.0, vmax=100.0, aspect="auto")

    ax.set_xticks(np.arange(len(defense_names)))
    ax.set_xticklabels(defense_names, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(attack_names)))
    ax.set_yticklabels(attack_names)
    ax.grid(False)

    for i in range(matrix_pct.shape[0]):
        for j in range(matrix_pct.shape[1]):
            val = float(matrix_pct[i, j])
            txt_color = "white" if val > 58 else "black"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=7.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Poison Leakage / ASR (%)")
    ax.set_title(title, fontweight="bold")
    return _save_fig(fig, stem, out_dir)


def plot_pareto_frontier(
    points: Dict[str, Tuple[float, float, float]],
    ylabel: str = "Residual Poison Leakage (%)",
    title: str = "Security-vs-Latency Pareto Frontier (Log Latency Scale)",
    stem: str = "fig4_pareto_frontier",
    out_dir: Path = PAPER_FIGURES_DIR,
) -> Path:
    """Scatter plot of (latency_p50_ms, error_rate, llm_calls) with non-overlapping callouts."""
    _configure_ieee_style()
    fig, ax = plt.subplots(figsize=(6.0, 3.5))

    # Explicit label offsets tuned for cold uncached CPU latencies (0.2 ms .. 30,000 ms).
    offsets = {
        "No-Defense": (8, 5),
        "Query-Paraphrase": (8, 6),
        "Embedding-Outlier": (10, -8),
        "TrustRAG-KMeans": (-72, -24),
        "RobustRAG-ITA": (-98, 18),
        "SCDF-Lexical": (12, 12),
        "SCDF": (16, 14),
        "SCDF+NLI-Cascaded": (-34, 18),
        "SCDF+NLI-Full": (14, 14),
    }
    for defense, (lat_ms, leak, llm_calls) in points.items():
        size = 65 + 30 * max(llm_calls, 1.0)
        x_val = max(lat_ms, 0.2)
        y_val = leak * 100.0
        ax.scatter(
            x_val,
            y_val,
            s=size,
            color=PALETTE.get(defense, "#444444"),
            edgecolors="black",
            linewidth=0.7,
            zorder=4,
        )
        label_txt = f"{defense} ({llm_calls:.1f}x LLM)" if llm_calls > 1.5 else defense
        use_arrow = defense in {
            "TrustRAG-KMeans",
            "SCDF-Lexical",
            "SCDF",
            "SCDF+NLI-Cascaded",
            "SCDF+NLI-Full",
            "RobustRAG-ITA",
        }
        ax.annotate(
            label_txt,
            (x_val, y_val),
            textcoords="offset points",
            xytext=offsets.get(defense, (8, 4)),
            fontsize=7.3,
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.65} if use_arrow else None,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
        )

    max_x = max((max(v[0], 1.0) for v in points.values()), default=300.0)
    ax.set_xscale("log")
    ax.set_xlim(0.14, max(600.0, max_x * 2.2))
    ax.set_xlabel("Uncached Median Defense Overhead Latency (ms, log scale)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-6, 114)
    ax.set_title(title, fontweight="bold", pad=8)
    return _save_fig(fig, stem, out_dir)


def plot_roc_curves(
    roc_inputs: Dict[str, Tuple[Sequence[int], Sequence[float]]],
    title: str = "Passage-Level Poison Detection ROC (4 Real Domains)",
    stem: str = "fig5_roc_curves",
    out_dir: Path = PAPER_FIGURES_DIR,
) -> Path:
    """Multi-defense ROC plot with AUROC values in legend."""
    _configure_ieee_style()
    fig, ax = plt.subplots(figsize=(5.1, 3.5))

    for defense, (y_true, y_score) in roc_inputs.items():
        if len(set(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_score)
        score_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            linewidth=1.8,
            color=PALETTE.get(defense, "#444444"),
            label=f"{defense} (AUROC = {score_auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0)
    ax.set_xlabel("False Positive Rate (Clean Quarantined)")
    ax.set_ylabel("True Positive Rate (Poison Quarantined)")
    ax.set_title(title, fontweight="bold", fontsize=9.3, pad=10)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94)
    return _save_fig(fig, stem, out_dir)


def plot_nli_signed_graph_case_study(
    labels: Sequence[str],
    signed_matrix: np.ndarray,
    pillar_scores: Dict[str, Sequence[float]],
    title: str = "Case Study (Banking BSA 31 CFR 1010): NLI Signed Graph & Pillar Scores",
    stem: str = "fig6_nli_case_study",
    out_dir: Path = PAPER_FIGURES_DIR,
) -> Path:
    """Two-panel diagnostic figure with generous spacing between colorbar and right y-axis."""
    _configure_ieee_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.2, 3.2), gridspec_kw={"width_ratios": [1.05, 1.25], "wspace": 0.52}
    )

    im = ax1.imshow(signed_matrix, cmap="RdBu", vmin=-1.5, vmax=1.0)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=7.5)
    ax1.grid(False)
    for i in range(signed_matrix.shape[0]):
        for j in range(signed_matrix.shape[1]):
            val = float(signed_matrix[i, j])
            ax1.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.8)
    ax1.set_title("(a) Signed NLI Matrix $W = E - \\lambda_c C$", fontsize=9, pad=6)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.2)

    y = np.arange(len(labels))
    bar_h = 0.24
    colors = {
        "Pillar 1 (Lure/Sybil)": "#E69F00",
        "Pillar 2 (Stickiness)": "#009E73",
        "NLI Graph (Diagnostic)": "#1B365D",
        "Pillar A (NLI)": "#1B365D",
        "Pillar B (Lure/Sybil)": "#E69F00",
        "Pillar C (Stickiness)": "#009E73",
    }
    for idx, (pname, vals) in enumerate(pillar_scores.items()):
        ax2.barh(
            y + (idx - 1) * bar_h,
            vals,
            height=bar_h,
            label=pname,
            color=colors.get(pname, "#555555"),
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.5)
    ax2.set_xlim(0, 1.06)
    ax2.set_xlabel("Normalized Anomaly Score")
    ax2.set_title("(b) Decomposed Pillar Scores", fontsize=9, pad=6)
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94)

    fig.suptitle(title, fontweight="bold", y=1.03, fontsize=10)
    return _save_fig(fig, stem, out_dir)
