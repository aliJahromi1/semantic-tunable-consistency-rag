"""Multi-seed ablation and sensitivity analysis runner for RAG consistency simulation.

Generates three CSV datasets (mean and std across seeds):
  1. update_intensity_sweep.csv (all policies across update intensities)
  2. alpha_sweep.csv            (LinUCB exploration parameter sensitivity)
  3. weight_sensitivity.csv     (reward weight profile sensitivity)

NOTE: Synthetic simulation results only; not empirical Milvus measurements.
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any, Sequence

from hybrid_simulation import (
    POLICY_NAMES,
    generate_semantic_workload,
    load_config,
    run_hybrid_experiment,
)
from simulation import write_csv


DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
DEFAULT_INTENSITIES: tuple[float, ...] = (0.1, 0.3, 0.5, 0.8, 1.0)
DEFAULT_ALPHAS: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)

WEIGHT_PROFILES: dict[str, tuple[float, float, float]] = {
    "default_25_30_45": (0.25, 0.30, 0.45),
    "latency_focused_50_20_30": (0.50, 0.20, 0.30),
    "freshness_focused_20_50_30": (0.20, 0.50, 0.30),
    "quality_focused_15_25_60": (0.15, 0.25, 0.60),
    "balanced_33_33_34": (0.33, 0.33, 0.34),
}

AGGREGATED_METRICS: tuple[str, ...] = (
    "avg_latency_ms",
    "p95_latency_ms",
    "avg_freshness_score",
    "avg_rag_quality_sim",
    "security_breach_rate",
    "integrity_breach_rate",
    "abort_rate",
    "avg_reward",
)


def parse_seeds(raw: str) -> tuple[int, ...]:
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    if not parts:
        raise ValueError("seeds must contain at least one integer")
    return tuple(int(item) for item in parts)


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    mean_val = statistics.mean(values)
    std_val = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean_val, std_val


def aggregate_seed_rows(
    seed_rows: Sequence[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if not seed_rows:
        raise ValueError("Cannot aggregate empty seed_rows")

    row: dict[str, Any] = dict(metadata)
    row["num_seeds"] = len(seed_rows)
    row["queries_per_seed"] = int(seed_rows[0]["queries"])

    for metric in AGGREGATED_METRICS:
        vals = [float(item[metric]) for item in seed_rows]
        mean_val, std_val = _mean_std(vals)
        row[f"{metric}_mean"] = round(mean_val, 6)
        row[f"{metric}_std"] = round(std_val, 6)

    row["total_security_breaches"] = sum(int(item["security_breaches"]) for item in seed_rows)
    row["total_integrity_breaches"] = sum(int(item["integrity_breaches"]) for item in seed_rows)
    row["total_aborts"] = sum(int(item["aborts"]) for item in seed_rows)
    return row


def run_update_intensity_sweep(
    queries: int,
    seeds: Sequence[int],
    intensities: Sequence[float],
    bounded_staleness_ms: float,
    freshness_budgets_ms: dict[str, float],
    latency_slo_ms: float,
    reward_weights: tuple[float, float, float],
    alpha: float,
    policies: tuple[str, ...] = POLICY_NAMES,
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for intensity in intensities:
        per_policy: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
        for seed in seeds:
            events = generate_semantic_workload(
                number_of_queries=queries,
                update_intensity=intensity,
                seed=seed,
            )
            _, summaries, _ = run_hybrid_experiment(
                events=events,
                bounded_staleness_ms=bounded_staleness_ms,
                freshness_budgets_ms=freshness_budgets_ms,
                latency_slo_ms=latency_slo_ms,
                reward_weights=reward_weights,
                alpha=alpha,
                policies=policies,
            )
            for summary in summaries:
                per_policy[str(summary["policy"])].append(summary)

        for policy in policies:
            output_rows.append(
                aggregate_seed_rows(
                    per_policy[policy],
                    metadata={
                        "update_intensity": round(float(intensity), 2),
                        "policy": policy,
                    },
                )
            )
    return output_rows


def run_alpha_sweep(
    queries: int,
    seeds: Sequence[int],
    intensities: Sequence[float],
    alphas: Sequence[float],
    bounded_staleness_ms: float,
    freshness_budgets_ms: dict[str, float],
    latency_slo_ms: float,
    reward_weights: tuple[float, float, float],
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for intensity in intensities:
        workloads = [
            generate_semantic_workload(
                number_of_queries=queries,
                update_intensity=intensity,
                seed=seed,
            )
            for seed in seeds
        ]
        for alpha in alphas:
            seed_summaries: list[dict[str, Any]] = []
            for events in workloads:
                _, summaries, _ = run_hybrid_experiment(
                    events=events,
                    bounded_staleness_ms=bounded_staleness_ms,
                    freshness_budgets_ms=freshness_budgets_ms,
                    latency_slo_ms=latency_slo_ms,
                    reward_weights=reward_weights,
                    alpha=alpha,
                    policies=("HybridRuleLinUCB",),
                )
                seed_summaries.append(summaries[0])

            output_rows.append(
                aggregate_seed_rows(
                    seed_summaries,
                    metadata={
                        "update_intensity": round(float(intensity), 2),
                        "alpha": round(float(alpha), 3),
                        "policy": "HybridRuleLinUCB",
                    },
                )
            )
    return output_rows


def run_weight_sensitivity(
    queries: int,
    seeds: Sequence[int],
    intensities: Sequence[float],
    weight_profiles: dict[str, tuple[float, float, float]],
    bounded_staleness_ms: float,
    freshness_budgets_ms: dict[str, float],
    latency_slo_ms: float,
    alpha: float,
    policies: tuple[str, ...] = ("Strong+Validator", "RuleOnly", "HybridRuleLinUCB"),
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for intensity in intensities:
        workloads = [
            generate_semantic_workload(
                number_of_queries=queries,
                update_intensity=intensity,
                seed=seed,
            )
            for seed in seeds
        ]
        for profile_name, weights in weight_profiles.items():
            per_policy: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
            for events in workloads:
                _, summaries, _ = run_hybrid_experiment(
                    events=events,
                    bounded_staleness_ms=bounded_staleness_ms,
                    freshness_budgets_ms=freshness_budgets_ms,
                    latency_slo_ms=latency_slo_ms,
                    reward_weights=weights,
                    alpha=alpha,
                    policies=policies,
                )
                for summary in summaries:
                    per_policy[str(summary["policy"])].append(summary)

            for policy in policies:
                output_rows.append(
                    aggregate_seed_rows(
                        per_policy[policy],
                        metadata={
                            "update_intensity": round(float(intensity), 2),
                            "weight_profile": profile_name,
                            "w_latency": weights[0],
                            "w_freshness": weights[1],
                            "w_quality": weights[2],
                            "policy": policy,
                        },
                    )
                )
    return output_rows


def main() -> None:
    cfg = load_config()
    rw = cfg.get("reward_weights", {"latency": 0.25, "freshness": 0.30, "quality": 0.45})

    parser = argparse.ArgumentParser(
        description="Multi-seed ablation and sensitivity runner for RAG consistency simulation"
    )
    parser.add_argument("--queries", type=int, default=int(cfg.get("queries_per_policy", 1000)))
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument(
        "--bounded-staleness-ms",
        type=float,
        default=float(cfg.get("bounded_staleness_ms", 40.0)),
    )
    parser.add_argument(
        "--latency-slo-ms", type=float, default=float(cfg.get("latency_slo_ms", 50.0))
    )
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=Path("results/sensitivity"))
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    budgets = {k: float(v) for k, v in cfg["freshness_budgets_ms"].items()}
    weights = (float(rw["latency"]), float(rw["freshness"]), float(rw["quality"]))

    intensity_rows = run_update_intensity_sweep(
        queries=args.queries,
        seeds=seeds,
        intensities=DEFAULT_INTENSITIES,
        bounded_staleness_ms=args.bounded_staleness_ms,
        freshness_budgets_ms=budgets,
        latency_slo_ms=args.latency_slo_ms,
        reward_weights=weights,
        alpha=args.alpha,
    )
    alpha_rows = run_alpha_sweep(
        queries=args.queries,
        seeds=seeds,
        intensities=(0.5, 0.8),
        alphas=DEFAULT_ALPHAS,
        bounded_staleness_ms=args.bounded_staleness_ms,
        freshness_budgets_ms=budgets,
        latency_slo_ms=args.latency_slo_ms,
        reward_weights=weights,
    )
    weight_rows = run_weight_sensitivity(
        queries=args.queries,
        seeds=seeds,
        intensities=(0.5, 0.8),
        weight_profiles=WEIGHT_PROFILES,
        bounded_staleness_ms=args.bounded_staleness_ms,
        freshness_budgets_ms=budgets,
        latency_slo_ms=args.latency_slo_ms,
        alpha=args.alpha,
    )

    write_csv(args.output_dir / "update_intensity_sweep.csv", intensity_rows)
    write_csv(args.output_dir / "alpha_sweep.csv", alpha_rows)
    write_csv(args.output_dir / "weight_sensitivity.csv", weight_rows)

    print("Multi-seed sensitivity & ablation analysis completed (SYNTHETIC DATA ONLY).")
    print(f"Queries/seed={args.queries} | Seeds={seeds}\n")

    for target_u in (0.5, 0.8):
        print(f"=== Multi-Seed Summary (update_intensity={target_u:.2f}) ===")
        header = (
            f"{'Policy':<29} | {'AvgLat (mean±std)':>17} | {'Q_sim':>5} | "
            f"{'SecBr':>5} | {'Abort':>5} | {'Reward (mean±std)':>17}"
        )
        print(header)
        print("-" * len(header))
        for r in intensity_rows:
            if r["update_intensity"] == target_u:
                lat_str = f"{r['avg_latency_ms_mean']:>7.2f}±{r['avg_latency_ms_std']:<5.2f}"
                rew_str = f"{r['avg_reward_mean']:>7.4f}±{r['avg_reward_std']:<6.4f}"
                print(
                    f"{r['policy']:<29} | {lat_str:>17} | "
                    f"{r['avg_rag_quality_sim_mean']:>5.3f} | "
                    f"{r['total_security_breaches']:>5d} | "
                    f"{r['total_aborts']:>5d} | {rew_str:>17}"
                )
        print()

    print("=== Alpha Sensitivity (HybridRuleLinUCB, update_intensity=0.80) ===")
    for r in alpha_rows:
        if r["update_intensity"] == 0.8:
            print(
                f"alpha={r['alpha']:<4.2f} | AvgLat={r['avg_latency_ms_mean']:>6.2f}ms | "
                f"Q_sim={r['avg_rag_quality_sim_mean']:.3f} | "
                f"Reward={r['avg_reward_mean']:.4f}±{r['avg_reward_std']:.4f} | "
                f"Aborts={r['total_aborts']}"
            )
    print()

    print("=== Reward Weight Sensitivity (update_intensity=0.80) ===")
    for profile_name in WEIGHT_PROFILES:
        subset = {
            r["policy"]: r
            for r in weight_rows
            if r["update_intensity"] == 0.8 and r["weight_profile"] == profile_name
        }
        print(
            f"{profile_name:<26} | "
            f"Strong+Val={subset['Strong+Validator']['avg_reward_mean']:.4f} | "
            f"RuleOnly={subset['RuleOnly']['avg_reward_mean']:.4f} | "
            f"Hybrid={subset['HybridRuleLinUCB']['avg_reward_mean']:.4f}"
        )

    print(f"\nSensitivity CSV files saved under: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()