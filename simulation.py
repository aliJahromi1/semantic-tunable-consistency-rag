"""Baseline simulation for consistency-level trade-offs in RAG retrieval.

IMPORTANT: This is an abstract, parameterized model. It is not an emulator of
Milvus internals and its synthetic latency/staleness values are not empirical
Milvus measurements. The model is intended for the first simulation milestone.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


CONSISTENCY_LEVELS = ("Strong", "Bounded", "Session", "Eventually")
DEFAULT_FRESHNESS_BUDGETS_MS = {
    "C0": 0.0,
    "C1": 5.0,
    "C2": 40.0,
    "C3": 250.0,
}


@dataclass(frozen=True)
class QuerySample:
    query_id: int
    semantic_class: str
    query_intent: str
    base_latency_ms: float
    global_visibility_lag_ms: float
    session_visibility_lag_ms: float


@dataclass(frozen=True)
class QueryResult:
    query_id: int
    consistency: str
    semantic_class: str
    query_intent: str
    base_latency_ms: float
    wait_time_ms: float
    total_latency_ms: float
    residual_staleness_ms: float
    freshness_budget_ms: float
    freshness_violation: bool


def _non_negative(value: float, field_name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field_name} must be a finite, non-negative number")
    return value


def simulate_query(
    sample: QuerySample,
    consistency: str,
    bounded_staleness_ms: float,
    freshness_budgets_ms: dict[str, float] | None = None,
) -> QueryResult:
    """Apply an abstract consistency policy to one synthetic RAG query.

    The visibility-lag inputs are externally generated, observable-like
    simulation variables. The function models the policy trade-off:
      - Strong: wait for the latest global state.
      - Bounded: wait until the residual global lag is within a budget.
      - Session: wait for the requesting session's latest write to be visible.
      - Eventually: do not wait for visibility.

    This mapping is conceptual and must be calibrated against the selected
    Milvus release before any real-system claims are made.
    """
    if consistency not in CONSISTENCY_LEVELS:
        raise ValueError(f"Unknown consistency level: {consistency}")

    bounded = _non_negative(bounded_staleness_ms, "bounded_staleness_ms")
    global_lag = _non_negative(sample.global_visibility_lag_ms, "global_visibility_lag_ms")
    session_lag = _non_negative(sample.session_visibility_lag_ms, "session_visibility_lag_ms")
    base_latency = _non_negative(sample.base_latency_ms, "base_latency_ms")

    if freshness_budgets_ms is None:
        freshness_budgets_ms = DEFAULT_FRESHNESS_BUDGETS_MS
    if sample.semantic_class not in freshness_budgets_ms:
        raise ValueError(f"Missing freshness budget for {sample.semantic_class}")
    freshness_budget = _non_negative(
        freshness_budgets_ms[sample.semantic_class],
        f"freshness budget for {sample.semantic_class}",
    )

    if consistency == "Strong":
        wait_time = global_lag
        residual_staleness = 0.0
    elif consistency == "Bounded":
        wait_time = max(0.0, global_lag - bounded)
        residual_staleness = min(global_lag, bounded)
    elif consistency == "Session":
        wait_time = session_lag
        residual_staleness = max(0.0, global_lag - wait_time)
    else:  # Eventually
        wait_time = 0.0
        residual_staleness = global_lag

    total_latency = base_latency + wait_time
    violation = residual_staleness > freshness_budget

    return QueryResult(
        query_id=sample.query_id,
        consistency=consistency,
        semantic_class=sample.semantic_class,
        query_intent=sample.query_intent,
        base_latency_ms=base_latency,
        wait_time_ms=wait_time,
        total_latency_ms=total_latency,
        residual_staleness_ms=residual_staleness,
        freshness_budget_ms=freshness_budget,
        freshness_violation=violation,
    )


def generate_workload(
    number_of_queries: int,
    update_intensity: float,
    seed: int,
) -> list[QuerySample]:
    """Generate reproducible synthetic query and visibility-lag samples.

    update_intensity is in [0, 1]. A higher value increases the expected
    visibility lag. The distributions are initial experimental assumptions,
    not measurements from Milvus or a production RAG deployment.
    """
    if number_of_queries <= 0:
        raise ValueError("number_of_queries must be greater than zero")
    if not 0.0 <= update_intensity <= 1.0:
        raise ValueError("update_intensity must be between 0 and 1")

    rng = random.Random(seed)
    classes = ("C0", "C1", "C2", "C3")
    class_weights = (0.05, 0.20, 0.60, 0.15)
    intents = ("latest", "general", "historical")
    intent_weights = (0.35, 0.50, 0.15)

    samples: list[QuerySample] = []
    for query_id in range(1, number_of_queries + 1):
        semantic_class = rng.choices(classes, weights=class_weights, k=1)[0]
        query_intent = rng.choices(intents, weights=intent_weights, k=1)[0]

        # Synthetic queue/visibility delay. The scale is deliberately kept
        # explicit so that it can later be replaced with measured values.
        mean_lag = 4.0 + 56.0 * update_intensity
        global_lag = max(0.0, rng.gauss(mean_lag, 0.35 * mean_lag + 1.0))
        session_lag = max(0.0, rng.gauss(0.45 * mean_lag, 0.20 * mean_lag + 0.5))
        base_latency = max(0.5, rng.gauss(8.0 + 5.0 * update_intensity, 1.5))

        samples.append(
            QuerySample(
                query_id=query_id,
                semantic_class=semantic_class,
                query_intent=query_intent,
                base_latency_ms=base_latency,
                global_visibility_lag_ms=global_lag,
                session_visibility_lag_ms=session_lag,
            )
        )
    return samples


def percentile(values: Iterable[float], percentile_value: float) -> float:
    values = sorted(float(value) for value in values)
    if not values:
        raise ValueError("Cannot calculate a percentile from an empty sequence")
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile_value must be between 0 and 100")
    index = max(0, math.ceil((percentile_value / 100.0) * len(values)) - 1)
    return values[index]


def summarize_results(results: list[QueryResult]) -> dict[str, float | int | str]:
    if not results:
        raise ValueError("No query results to summarize")

    latencies = [result.total_latency_ms for result in results]
    staleness = [result.residual_staleness_ms for result in results]
    violations = sum(result.freshness_violation for result in results)
    return {
        "consistency": results[0].consistency,
        "queries": len(results),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 4),
        "p95_latency_ms": round(percentile(latencies, 95), 4),
        "p99_latency_ms": round(percentile(latencies, 99), 4),
        "avg_residual_staleness_ms": round(sum(staleness) / len(staleness), 4),
        "p95_residual_staleness_ms": round(percentile(staleness, 95), 4),
        "freshness_violations": violations,
        "freshness_violation_rate": round(violations / len(results), 6),
        "avg_wait_time_ms": round(
            sum(result.wait_time_ms for result in results) / len(results), 4
        ),
    }


def run_baselines(
    samples: list[QuerySample],
    bounded_staleness_ms: float,
    freshness_budgets_ms: dict[str, float] | None = None,
) -> tuple[list[QueryResult], list[dict[str, float | int | str]]]:
    all_results: list[QueryResult] = []
    summaries: list[dict[str, float | int | str]] = []
    for level in CONSISTENCY_LEVELS:
        results = [
            simulate_query(sample, level, bounded_staleness_ms, freshness_budgets_ms)
            for sample in samples
        ]
        all_results.extend(results)
        summaries.append(summarize_results(results))
    return all_results, summaries


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG consistency baseline simulator")
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--update-intensity", type=float, default=0.5)
    parser.add_argument("--bounded-staleness-ms", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    samples = generate_workload(args.queries, args.update_intensity, args.seed)
    all_results, summaries = run_baselines(samples, args.bounded_staleness_ms)

    detail_rows = [asdict(result) for result in all_results]
    write_csv(args.output_dir / "baseline_details.csv", detail_rows)
    write_csv(args.output_dir / "baseline_summary.csv", summaries)

    print("Abstract RAG consistency simulation completed.")
    print(f"Queries per policy: {args.queries}")
    print(f"Update intensity: {args.update_intensity:.2f}")
    print(f"Bounded staleness parameter (simulation only): {args.bounded_staleness_ms:.1f} ms")
    print("\nSummary:")
    for row in summaries:
        print(
            f"{row['consistency']:>10} | "
            f"avg={row['avg_latency_ms']:>8.2f} ms | "
            f"p95={row['p95_latency_ms']:>8.2f} ms | "
            f"stale={row['avg_residual_staleness_ms']:>7.2f} ms | "
            f"violations={row['freshness_violation_rate']:.1%}"
        )
    print(f"\nCSV files saved under: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
