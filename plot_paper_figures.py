"""Generate publication-grade (300 DPI PNG + vector PDF) paper figures
from Phase 1 simulation CSVs and Phase 2-B live Milvus 3.0.7 + MiniLM CSVs.
"""
from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = RESULTS_DIR / "paper_figures"

POLICY_ORDER: tuple[str, ...] = (
    "Strong",
    "Strong+Validator",
    "Bounded",
    "Session",
    "Eventually",
    "UnconstrainedLinUCB",
    "UnconstrainedLinUCB+Validator",
    "RuleOnly",
    "HybridRuleLinUCB",
)

POLICY_SHORT: dict[str, str] = {
    "Strong": "Strong",
    "Strong+Validator": "Strong+Val",
    "Bounded": "Bounded",
    "Session": "Session",
    "Eventually": "Eventually",
    "UnconstrainedLinUCB": "Unc-LinUCB",
    "UnconstrainedLinUCB+Validator": "Unc-LinUCB+Val",
    "RuleOnly": "RuleOnly",
    "HybridRuleLinUCB": "Hybrid (Ours)",
}

# Okabe-Ito colorblind-safe palette
PALETTE: dict[str, str] = {
    "Strong": "#0072B2",
    "Strong+Validator": "#56B4E9",
    "Bounded": "#E69F00",
    "Session": "#CC79A7",
    "Eventually": "#D55E00",
    "UnconstrainedLinUCB": "#8C564B",
    "UnconstrainedLinUCB+Validator": "#999999",
    "RuleOnly": "#F0E442",
    "HybridRuleLinUCB": "#009E73",
}

ARM_COLORS: dict[str, str] = {
    "Strong": "#0072B2",
    "Bounded": "#E69F00",
    "Session": "#CC79A7",
    "Eventually": "#D55E00",
}


def setup_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.30,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV file: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _pick_col(rows: list[dict[str, str]], candidates: Sequence[str]) -> str:
    if not rows:
        raise ValueError("Empty CSV table")
    headers = set(rows[0].keys())
    for c in candidates:
        if c in headers:
            return c
    raise KeyError(f"None of {candidates} found in CSV headers: {sorted(headers)}")


def _pick_optional_col(
    rows: list[dict[str, str]], candidates: Sequence[str]
) -> str | None:
    if not rows:
        return None
    headers = set(rows[0].keys())
    for c in candidates:
        if c in headers:
            return c
    return None


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"  [saved] {png_path.relative_to(ROOT)} & {pdf_path.relative_to(ROOT)}")


def plot_fig1_phase1_ablation() -> None:
    rows = read_csv_rows(RESULTS_DIR / "hybrid_summary.csv")
    pol_col = _pick_col(rows, ("policy", "policy_name"))
    lat_col = _pick_col(
        rows,
        (
            "avg_total_latency_ms_mean",
            "avg_latency_ms_mean",
            "avg_total_latency_ms",
            "avg_latency_ms",
            "mean_latency_ms",
        ),
    )
    rew_col = _pick_col(
        rows,
        ("avg_reward_mean", "avg_reward", "mean_reward", "reward"),
    )
    rew_std_col = _pick_optional_col(rows, ("avg_reward_std", "reward_std", "std_reward"))
    sec_col = _pick_optional_col(
        rows, ("security_breaches_total", "security_breaches", "sec_breaches")
    )
    int_col = _pick_optional_col(
        rows, ("integrity_breaches_total", "integrity_breaches", "int_breaches")
    )
    abt_col = _pick_optional_col(rows, ("aborts_total", "aborts", "hard_freshness_violations"))

    by_pol = {r[pol_col]: r for r in rows}
    policies = [p for p in POLICY_ORDER if p in by_pol]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel (a): Latency vs Reward Pareto scatter
    for p in policies:
        r = by_pol[p]
        x = float(r[lat_col])
        y = float(r[rew_col])
        yerr = float(r[rew_std_col]) if rew_std_col else 0.0
        is_ours = p == "HybridRuleLinUCB"
        ax1.errorbar(
            x,
            y,
            yerr=yerr if yerr > 0 else None,
            fmt="*" if is_ours else "o",
            markersize=12 if is_ours else 7.5,
            color=PALETTE.get(p, "#333333"),
            ecolor=PALETTE.get(p, "#333333"),
            elinewidth=1.2,
            capsize=3,
            markeredgecolor="black",
            markeredgewidth=0.8,
            zorder=5 if is_ours else 3,
        )
        dx, dy = (4, -10) if p in ("Bounded", "Eventually") else (4, 4)
        if p == "HybridRuleLinUCB":
            dx, dy = (-42, -14)
        elif p == "Strong+Validator":
            dx, dy = (-46, 6)
        ax1.annotate(
            POLICY_SHORT.get(p, p),
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if is_ours else "normal",
        )

    ax1.set_title("(a) Phase 1 Simulation: Latency vs. Hybrid Reward")
    ax1.set_xlabel("Mean End-to-End Latency (ms)")
    ax1.set_ylabel("Mean Hybrid Reward $R_t$")

    # Panel (b): Safety violations & aborts breakdown
    x_idx = list(range(len(policies)))
    sec_vals = [float(by_pol[p][sec_col]) if sec_col else 0.0 for p in policies]
    int_vals = [float(by_pol[p][int_col]) if int_col else 0.0 for p in policies]
    abt_vals = [float(by_pol[p][abt_col]) if abt_col else 0.0 for p in policies]

    ax2.bar(x_idx, sec_vals, label="ACL Security Breaches", color="#D55E00", width=0.58)
    ax2.bar(
        x_idx,
        int_vals,
        bottom=sec_vals,
        label="Version/Hash Integrity Breaches",
        color="#E69F00",
        width=0.58,
    )
    bot2 = [s + i for s, i in zip(sec_vals, int_vals)]
    ax2.bar(
        x_idx,
        abt_vals,
        bottom=bot2,
        label="Hard Freshness Aborts",
        color="#CC79A7",
        width=0.58,
    )
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([POLICY_SHORT.get(p, p) for p in policies], rotation=28, ha="right")
    ax2.set_title("(b) Phase 1 Simulation: Cumulative Safety Violations")
    ax2.set_ylabel("Total Violations / Aborts")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    save_figure(fig, "fig1_phase1_ablation_tradeoff")


def plot_fig2_phase1_sensitivity() -> None:
    u_rows = read_csv_rows(RESULTS_DIR / "sensitivity" / "update_intensity_sweep.csv")
    a_rows = read_csv_rows(RESULTS_DIR / "sensitivity" / "alpha_sweep.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel (a): Update intensity sweep
    u_x_col = _pick_col(u_rows, ("update_intensity", "lambda_u", "intensity"))
    u_pol_col = _pick_col(u_rows, ("policy", "policy_name"))
    u_y_col = _pick_col(u_rows, ("avg_reward_mean", "avg_reward", "mean_reward"))
    u_std_col = _pick_optional_col(u_rows, ("avg_reward_std", "reward_std"))

    focus_policies = (
        "HybridRuleLinUCB",
        "Strong+Validator",
        "RuleOnly",
        "UnconstrainedLinUCB+Validator",
        "Bounded",
        "Eventually",
    )
    for pol in focus_policies:
        sub = sorted(
            [r for r in u_rows if r[u_pol_col] == pol],
            key=lambda r: float(r[u_x_col]),
        )
        if not sub:
            continue
        xs = [float(r[u_x_col]) for r in sub]
        ys = [float(r[u_y_col]) for r in sub]
        errs = [float(r[u_std_col]) for r in sub] if u_std_col else None
        is_ours = pol == "HybridRuleLinUCB"
        ax1.errorbar(
            xs,
            ys,
            yerr=errs,
            marker="s" if is_ours else "o",
            linewidth=2.3 if is_ours else 1.4,
            markersize=6 if is_ours else 4.5,
            capsize=2.5,
            color=PALETTE.get(pol, "#333333"),
            label=POLICY_SHORT.get(pol, pol),
        )

    ax1.set_title("(a) Sensitivity to Workload Update Intensity")
    ax1.set_xlabel("Update Intensity ($\\lambda_u$)")
    ax1.set_ylabel("Mean Hybrid Reward $R_t$")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, ncol=2)

    # Panel (b): LinUCB alpha sweep
    a_x_col = _pick_col(a_rows, ("alpha",))
    a_pol_col = _pick_optional_col(a_rows, ("policy", "policy_name"))
    a_y_col = _pick_col(a_rows, ("avg_reward_mean", "avg_reward", "mean_reward"))
    a_std_col = _pick_optional_col(a_rows, ("avg_reward_std", "reward_std"))

    pol_groups = (
        sorted({r[a_pol_col] for r in a_rows}) if a_pol_col else ["HybridRuleLinUCB"]
    )
    for pol in pol_groups:
        sub = (
            [r for r in a_rows if r[a_pol_col] == pol]
            if a_pol_col
            else list(a_rows)
        )
        sub = sorted(sub, key=lambda r: float(r[a_x_col]))
        xs = [float(r[a_x_col]) for r in sub]
        ys = [float(r[a_y_col]) for r in sub]
        errs = [float(r[a_std_col]) for r in sub] if a_std_col else None
        ax2.errorbar(
            xs,
            ys,
            yerr=errs,
            marker="D",
            linewidth=2.1,
            markersize=5.5,
            capsize=3,
            color=PALETTE.get(pol, "#009E73"),
            label=POLICY_SHORT.get(pol, pol),
        )

    ax2.set_title("(b) Sensitivity to LinUCB Exploration Parameter ($\\alpha$)")
    ax2.set_xlabel("Exploration Coefficient $\\alpha$")
    ax2.set_ylabel("Mean Hybrid Reward $R_t$")
    if len(pol_groups) > 1:
        ax2.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    save_figure(fig, "fig2_phase1_sensitivity_sweeps")


def plot_fig3_milvus_latency_reward() -> None:
    rows = read_csv_rows(RESULTS_DIR / "milvus_live_minilm" / "milvus_live_aggregated.csv")
    write_rates = sorted({float(r["write_rate_per_sec"]) for r in rows})
    by_key = {(float(r["write_rate_per_sec"]), r["policy"]): r for r in rows}
    policies = [p for p in POLICY_ORDER if any((wr, p) in by_key for wr in write_rates)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    x = list(range(len(policies)))
    width = 0.37
    wr_colors = ("#4C78A8", "#F58518")

    # Panel (a): Retrieval latency (mean ± std) + P95 markers
    for idx, wr in enumerate(write_rates):
        offset = (idx - 0.5) * width
        means = [float(by_key[(wr, p)]["avg_retrieval_ms_mean"]) for p in policies]
        stds = [float(by_key[(wr, p)]["avg_retrieval_ms_std"]) for p in policies]
        p95s = [float(by_key[(wr, p)]["p95_retrieval_ms_mean"]) for p in policies]
        pos = [xi + offset for xi in x]

        ax1.bar(
            pos,
            means,
            yerr=stds,
            width=width,
            capsize=2.5,
            color=wr_colors[idx % len(wr_colors)],
            edgecolor="black",
            linewidth=0.5,
            label=f"Mean ({wr:.0f} writes/s)",
        )
        ax1.scatter(
            pos,
            p95s,
            marker="^",
            s=36,
            color="#111111",
            zorder=5,
            label="P95 Latency" if idx == 0 else None,
        )

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([POLICY_SHORT[p] for p in policies], rotation=28, ha="right")
    ax1.set_ylabel("Milvus Retrieval Latency (ms, log scale)")
    ax1.set_title("(a) Live Milvus 3.0.7 Retrieval Latency (Mean & P95)")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9)

    # Panel (b): Hybrid reward (mean ± std)
    for idx, wr in enumerate(write_rates):
        offset = (idx - 0.5) * width
        means = [float(by_key[(wr, p)]["avg_reward_mean"]) for p in policies]
        stds = [float(by_key[(wr, p)]["avg_reward_std"]) for p in policies]
        pos = [xi + offset for xi in x]

        ax2.bar(
            pos,
            means,
            yerr=stds,
            width=width,
            capsize=2.5,
            color=wr_colors[idx % len(wr_colors)],
            edgecolor="black",
            linewidth=0.5,
            label=f"{wr:.0f} writes/s (3 seeds)",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([POLICY_SHORT[p] for p in policies], rotation=28, ha="right")
    ax2.set_ylim(0.0, 1.02)
    ax2.set_ylabel("Mean Hybrid Reward $R_t$ (mean $\\pm$ std)")
    ax2.set_title("(b) Live Milvus 3.0.7 Hybrid Reward (all-MiniLM-L6-v2)")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    save_figure(fig, "fig3_milvus_live_latency_reward")


def plot_fig4_milvus_quality_safety() -> None:
    rows = read_csv_rows(RESULTS_DIR / "milvus_live_minilm" / "milvus_live_aggregated.csv")
    write_rates = sorted({float(r["write_rate_per_sec"]) for r in rows})
    by_key = {(float(r["write_rate_per_sec"]), r["policy"]): r for r in rows}
    policies = [p for p in POLICY_ORDER if any((wr, p) in by_key for wr in write_rates)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    x = list(range(len(policies)))
    width = 0.37
    wr_colors = ("#2B8CBE", "#E34A33")

    # Panel (a): Semantic Recall@5 (mean ± std)
    for idx, wr in enumerate(write_rates):
        offset = (idx - 0.5) * width
        means = [float(by_key[(wr, p)]["avg_recall_at_k_mean"]) for p in policies]
        stds = [float(by_key[(wr, p)]["avg_recall_at_k_std"]) for p in policies]
        pos = [xi + offset for xi in x]
        ax1.bar(
            pos,
            means,
            yerr=stds,
            width=width,
            capsize=2.5,
            color=wr_colors[idx % len(wr_colors)],
            edgecolor="black",
            linewidth=0.5,
            label=f"{wr:.0f} writes/s",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([POLICY_SHORT[p] for p in policies], rotation=28, ha="right")
    ax1.set_ylim(0.45, 1.02)
    ax1.set_ylabel("Semantic Recall@5 (384-dim MiniLM)")
    ax1.set_title("(a) Live Retrieval Recall@5 Under Concurrent Updates")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9)

    # Panel (b): Total safety breaches + aborts summed across both write rates (1,800 queries)
    sec_tot = [
        sum(float(by_key[(wr, p)]["security_breaches_total"]) for wr in write_rates)
        for p in policies
    ]
    int_tot = [
        sum(float(by_key[(wr, p)]["integrity_breaches_total"]) for wr in write_rates)
        for p in policies
    ]
    pure_aborts = [
        max(
            0.0,
            sum(float(by_key[(wr, p)]["aborts_total"]) for wr in write_rates)
            - s
            - i,
        )
        for p, s, i in zip(policies, sec_tot, int_tot)
    ]

    ax2.bar(x, sec_tot, label="ACL Security Breaches", color="#D55E00", width=0.58)
    ax2.bar(
        x,
        int_tot,
        bottom=sec_tot,
        label="Version/Hash Integrity Breaches",
        color="#E69F00",
        width=0.58,
    )
    bot2 = [s + i for s, i in zip(sec_tot, int_tot)]
    ax2.bar(
        x,
        pure_aborts,
        bottom=bot2,
        label="Freshness Budget Aborts",
        color="#CC79A7",
        width=0.58,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([POLICY_SHORT[p] for p in policies], rotation=28, ha="right")
    ax2.set_ylabel("Total Incidents Across 1,800 Live Queries")
    ax2.set_title("(b) Live Safety Invariant Verification (Zero-Leakage Check)")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    save_figure(fig, "fig4_milvus_live_quality_safety")


def plot_fig5_milvus_arm_adaptation() -> None:
    cls_rows = read_csv_rows(RESULTS_DIR / "milvus_live_minilm" / "milvus_live_by_class.csv")
    agg_rows = read_csv_rows(RESULTS_DIR / "milvus_live_minilm" / "milvus_live_aggregated.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.2))
    classes = ("C0", "C1", "C2", "C3")
    arms = ("Strong", "Bounded", "Session", "Eventually")

    # Panel (a): HybridRuleLinUCB arm distribution by semantic class
    hyb_cls = [r for r in cls_rows if r["policy"] == "HybridRuleLinUCB"]
    pct_by_arm: dict[str, list[float]] = {a: [] for a in arms}
    for cls in classes:
        sub = [r for r in hyb_cls if r["semantic_class"] == cls]
        counts = {
            "Strong": sum(float(r["pulls_strong"]) for r in sub),
            "Bounded": sum(float(r["pulls_bounded"]) for r in sub),
            "Session": sum(float(r["pulls_session"]) for r in sub),
            "Eventually": sum(float(r["pulls_eventually"]) for r in sub),
        }
        tot = max(1.0, sum(counts.values()))
        for a in arms:
            pct_by_arm[a].append(100.0 * counts[a] / tot)

    x_cls = list(range(len(classes)))
    bottoms = [0.0] * len(classes)
    for a in arms:
        vals = pct_by_arm[a]
        ax1.bar(
            x_cls,
            vals,
            bottom=bottoms,
            width=0.55,
            color=ARM_COLORS[a],
            edgecolor="black",
            linewidth=0.5,
            label=a,
        )
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    ax1.set_xticks(x_cls)
    ax1.set_xticklabels(
        [
            "C0\n(Archival)",
            "C1\n(Internal Docs)",
            "C2\n(Operational)",
            "C3\n(Security/ACL)",
        ]
    )
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Selected Consistency Share (%)")
    ax1.set_title("(a) HybridRuleLinUCB Policy Mix by Semantic Class")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, ncol=2)

    # Panel (b): Shift in total arm pulls from 10/s to 25/s
    hyb_agg = sorted(
        [r for r in agg_rows if r["policy"] == "HybridRuleLinUCB"],
        key=lambda r: float(r["write_rate_per_sec"]),
    )
    x_arms = list(range(len(arms)))
    w = 0.36
    wr_colors = ("#4C78A8", "#F58518")
    for idx, r in enumerate(hyb_agg):
        wr = float(r["write_rate_per_sec"])
        tot = max(1.0, float(r["total_queries"]))
        shares = [
            100.0 * float(r["pulls_strong_total"]) / tot,
            100.0 * float(r["pulls_bounded_total"]) / tot,
            100.0 * float(r["pulls_session_total"]) / tot,
            100.0 * float(r["pulls_eventually_total"]) / tot,
        ]
        pos = [xi + (idx - 0.5) * w for xi in x_arms]
        bars = ax2.bar(
            pos,
            shares,
            width=w,
            color=wr_colors[idx % len(wr_colors)],
            edgecolor="black",
            linewidth=0.5,
            label=f"Write Rate = {wr:.0f}/s",
        )
        for bar, val in zip(bars, shares):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax2.set_xticks(x_arms)
    ax2.set_xticklabels(arms)
    ax2.set_ylim(0, 68)
    ax2.set_ylabel("Overall Selection Share (%)")
    ax2.set_title("(b) Online Bandit Adaptation Under Higher Write Contention")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    save_figure(fig, "fig5_milvus_arm_adaptation")


def plot_fig6_online_convergence() -> None:
    rows = read_csv_rows(RESULTS_DIR / "milvus_live_minilm" / "milvus_live_details.csv")
    max_wr = max(float(r["write_rate_per_sec"]) for r in rows)
    sub = [r for r in rows if math.isclose(float(r["write_rate_per_sec"]), max_wr)]

    focus = (
        "HybridRuleLinUCB",
        "Strong+Validator",
        "RuleOnly",
        "UnconstrainedLinUCB",
        "Bounded",
    )
    window = 25

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    for pol in focus:
        pol_rows = [r for r in sub if r["policy"] == pol]
        by_qid: dict[int, list[float]] = {}
        for r in pol_rows:
            by_qid.setdefault(int(r["query_id"]), []).append(float(r["reward"]))
        qids = sorted(by_qid)
        mean_curve = [statistics.mean(by_qid[q]) for q in qids]

        rolling_x: list[int] = []
        rolling_y: list[float] = []
        for i in range(window - 1, len(mean_curve)):
            rolling_x.append(qids[i])
            rolling_y.append(statistics.mean(mean_curve[i - window + 1 : i + 1]))

        is_ours = pol == "HybridRuleLinUCB"
        ax.plot(
            rolling_x,
            rolling_y,
            linewidth=2.4 if is_ours else 1.5,
            color=PALETTE.get(pol, "#333333"),
            label=POLICY_SHORT.get(pol, pol),
            zorder=5 if is_ours else 3,
        )

    ax.set_title(
        f"Online Convergence on Live Milvus 3.0.7 (Rolling {window}-Query Reward, {max_wr:.0f} writes/s)"
    )
    ax.set_xlabel("Query Step $t$")
    ax.set_ylabel("Rolling Mean Hybrid Reward $R_t$")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")

    fig.tight_layout()
    save_figure(fig, "fig6_online_convergence_curve")


def main() -> None:
    setup_publication_style()
    print(f"Generating publication figures into: {OUT_DIR.resolve()}\n")
    plot_fig1_phase1_ablation()
    plot_fig2_phase1_sensitivity()
    plot_fig3_milvus_latency_reward()
    plot_fig4_milvus_quality_safety()
    plot_fig5_milvus_arm_adaptation()
    plot_fig6_online_convergence()
    print("\nAll 6 publication figures generated successfully.")


if __name__ == "__main__":
    main()