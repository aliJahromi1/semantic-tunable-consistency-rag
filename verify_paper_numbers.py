"""Audit and verify every number reported in the paper tables and prose
against the generated CSV artifacts in `results/`.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# Ground-truth numbers reported in Table II of the paper
REPORTED_TABLE_II: list[tuple[float, str, dict[str, float | int]]] = [
    # write_rate = 10.0/s
    (10.0, "Strong", {"ret_m": 5.22, "ret_s": 0.45, "p95": 8.18, "rec": 0.873, "q": 0.867, "sec": 78, "int": 3, "abt": 81, "rew_m": 0.7326, "rew_s": 0.1404}),
    (10.0, "Strong+Validator", {"ret_m": 5.37, "ret_s": 0.43, "p95": 8.12, "rec": 0.945, "q": 0.940, "sec": 0, "int": 0, "abt": 0, "rew_m": 0.8988, "rew_s": 0.0042}),
    (10.0, "Bounded", {"ret_m": 3.83, "ret_s": 0.29, "p95": 4.35, "rec": 0.668, "q": 0.664, "sec": 72, "int": 211, "abt": 267, "rew_m": 0.3476, "rew_s": 0.1555}),
    (10.0, "Session", {"ret_m": 17.03, "ret_s": 1.06, "p95": 120.54, "rec": 0.760, "q": 0.754, "sec": 134, "int": 62, "abt": 193, "rew_m": 0.4930, "rew_s": 0.1420}),
    (10.0, "Eventually", {"ret_m": 3.74, "ret_s": 0.12, "p95": 4.23, "rec": 0.675, "q": 0.671, "sec": 72, "int": 202, "abt": 259, "rew_m": 0.3650, "rew_s": 0.1552}),
    (10.0, "UnconstrainedLinUCB", {"ret_m": 4.90, "ret_s": 0.24, "p95": 7.99, "rec": 0.858, "q": 0.852, "sec": 79, "int": 17, "abt": 95, "rew_m": 0.7075, "rew_s": 0.1372}),
    (10.0, "UnconstrainedLinUCB+Validator", {"ret_m": 8.13, "ret_s": 0.84, "p95": 9.32, "rec": 0.917, "q": 0.914, "sec": 0, "int": 0, "abt": 2, "rew_m": 0.8840, "rew_s": 0.0123}),
    (10.0, "RuleOnly", {"ret_m": 18.89, "ret_s": 1.34, "p95": 127.03, "rec": 0.927, "q": 0.924, "sec": 0, "int": 0, "abt": 0, "rew_m": 0.8754, "rew_s": 0.0081}),
    (10.0, "HybridRuleLinUCB", {"ret_m": 7.66, "ret_s": 0.71, "p95": 8.65, "rec": 0.927, "q": 0.923, "sec": 0, "int": 0, "abt": 0, "rew_m": 0.8896, "rew_s": 0.0081}),
    # write_rate = 25.0/s
    (25.0, "Strong", {"ret_m": 5.79, "ret_s": 0.37, "p95": 8.36, "rec": 0.804, "q": 0.799, "sec": 150, "int": 2, "abt": 152, "rew_m": 0.5826, "rew_s": 0.1753}),
    (25.0, "Strong+Validator", {"ret_m": 5.80, "ret_s": 0.57, "p95": 8.31, "rec": 0.936, "q": 0.932, "sec": 0, "int": 0, "abt": 0, "rew_m": 0.8907, "rew_s": 0.0098}),
    (25.0, "Bounded", {"ret_m": 3.66, "ret_s": 0.02, "p95": 4.09, "rec": 0.554, "q": 0.550, "sec": 141, "int": 276, "abt": 384, "rew_m": 0.1039, "rew_s": 0.1395}),
    (25.0, "Session", {"ret_m": 17.48, "ret_s": 0.81, "p95": 116.76, "rec": 0.671, "q": 0.667, "sec": 182, "int": 110, "abt": 277, "rew_m": 0.3147, "rew_s": 0.1263}),
    (25.0, "Eventually", {"ret_m": 3.72, "ret_s": 0.06, "p95": 4.21, "rec": 0.571, "q": 0.567, "sec": 140, "int": 262, "abt": 366, "rew_m": 0.1410, "rew_s": 0.1640}),
    (25.0, "UnconstrainedLinUCB", {"ret_m": 6.32, "ret_s": 1.36, "p95": 8.42, "rec": 0.788, "q": 0.783, "sec": 151, "int": 19, "abt": 167, "rew_m": 0.5533, "rew_s": 0.1601}),
    (25.0, "UnconstrainedLinUCB+Validator", {"ret_m": 8.65, "ret_s": 0.20, "p95": 11.71, "rec": 0.894, "q": 0.895, "sec": 0, "int": 0, "abt": 3, "rew_m": 0.8708, "rew_s": 0.0082}),
    (25.0, "RuleOnly", {"ret_m": 17.83, "ret_s": 1.50, "p95": 118.97, "rec": 0.900, "q": 0.900, "sec": 0, "int": 0, "abt": 1, "rew_m": 0.8629, "rew_s": 0.0111}),
    (25.0, "HybridRuleLinUCB", {"ret_m": 8.54, "ret_s": 0.40, "p95": 9.67, "rec": 0.913, "q": 0.912, "sec": 0, "int": 0, "abt": 0, "rew_m": 0.8803, "rew_s": 0.0084}),
]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Auditor:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check_float(self, label: str, expected: float, actual: float, tol: float) -> None:
        if math.isclose(expected, actual, abs_tol=tol):
            self.passed += 1
        else:
            self.failed += 1
            print(f"[MISMATCH] {label}: paper={expected}, csv={actual}")

    def check_int(self, label: str, expected: int, actual: int) -> None:
        if expected == actual:
            self.passed += 1
        else:
            self.failed += 1
            print(f"[MISMATCH] {label}: paper={expected}, csv={actual}")


def main() -> None:
    audit = Auditor()

    # 1. Verify Table II against milvus_live_aggregated.csv
    agg_rows = load_csv(RESULTS / "milvus_live_minilm" / "milvus_live_aggregated.csv")
    by_key = {(float(r["write_rate_per_sec"]), r["policy"]): r for r in agg_rows}

    for wr, pol, exp in REPORTED_TABLE_II:
        row = by_key[(wr, pol)]
        tag = f"TableII[{wr:.0f}/s, {pol}]"
        audit.check_float(f"{tag}.ret_mean", float(exp["ret_m"]), float(row["avg_retrieval_ms_mean"]), 0.006)
        audit.check_float(f"{tag}.ret_std", float(exp["ret_s"]), float(row["avg_retrieval_ms_std"]), 0.006)
        audit.check_float(f"{tag}.p95", float(exp["p95"]), float(row["p95_retrieval_ms_mean"]), 0.006)
        audit.check_float(f"{tag}.rec", float(exp["rec"]), float(row["avg_recall_at_k_mean"]), 0.0006)
        audit.check_float(f"{tag}.q_rag", float(exp["q"]), float(row["avg_rag_quality_sim_mean"]), 0.0006)
        audit.check_int(f"{tag}.sec", int(exp["sec"]), int(row["security_breaches_total"]))
        audit.check_int(f"{tag}.int", int(exp["int"]), int(row["integrity_breaches_total"]))
        audit.check_int(f"{tag}.abt", int(exp["abt"]), int(row["aborts_total"]))
        audit.check_float(f"{tag}.rew_mean", float(exp["rew_m"]), float(row["avg_reward_mean"]), 0.00006)
        audit.check_float(f"{tag}.rew_std", float(exp["rew_s"]), float(row["avg_reward_std"]), 0.00006)

    # 2. Verify prose claims for Phase 2-B (arm pulls, embedding latency, latency reductions)
    h10 = by_key[(10.0, "HybridRuleLinUCB")]
    h25 = by_key[(25.0, "HybridRuleLinUCB")]
    r10 = by_key[(10.0, "RuleOnly")]
    r25 = by_key[(25.0, "RuleOnly")]

    audit.check_int("ArmPulls[10/s].Strong", 458, int(h10["pulls_strong_total"]))
    audit.check_int("ArmPulls[10/s].Bounded", 305, int(h10["pulls_bounded_total"]))
    audit.check_int("ArmPulls[10/s].Session", 96, int(h10["pulls_session_total"]))
    audit.check_int("ArmPulls[10/s].Eventually", 41, int(h10["pulls_eventually_total"]))

    audit.check_int("ArmPulls[25/s].Strong", 503, int(h25["pulls_strong_total"]))
    audit.check_int("ArmPulls[25/s].Bounded", 263, int(h25["pulls_bounded_total"]))
    audit.check_int("ArmPulls[25/s].Session", 94, int(h25["pulls_session_total"]))
    audit.check_int("ArmPulls[25/s].Eventually", 40, int(h25["pulls_eventually_total"]))

    audit.check_float("EmbedMs[10/s]", 13.27, float(h10["avg_embedding_ms_mean"]), 0.01)
    audit.check_float("EmbedMs[25/s]", 14.58, float(h25["avg_embedding_ms_mean"]), 0.01)

    red_mean_10 = 100.0 * (float(r10["avg_retrieval_ms_mean"]) - float(h10["avg_retrieval_ms_mean"])) / float(r10["avg_retrieval_ms_mean"])
    red_mean_25 = 100.0 * (float(r25["avg_retrieval_ms_mean"]) - float(h25["avg_retrieval_ms_mean"])) / float(r25["avg_retrieval_ms_mean"])
    red_p95_10 = 100.0 * (float(r10["p95_retrieval_ms_mean"]) - float(h10["p95_retrieval_ms_mean"])) / float(r10["p95_retrieval_ms_mean"])
    red_p95_25 = 100.0 * (float(r25["p95_retrieval_ms_mean"]) - float(h25["p95_retrieval_ms_mean"])) / float(r25["p95_retrieval_ms_mean"])

    audit.check_float("MeanLatReduction[10/s]%", 59.4, red_mean_10, 0.15)
    audit.check_float("MeanLatReduction[25/s]%", 52.1, red_mean_25, 0.15)
    audit.check_float("P95LatReduction[10/s]%", 93.2, red_p95_10, 0.15)
    audit.check_float("P95LatReduction[25/s]%", 91.9, red_p95_25, 0.15)

    # 3. Verify class-stratified allocation claims (Fig. 5a)
    cls_rows = load_csv(RESULTS / "milvus_live_minilm" / "milvus_live_by_class.csv")
    hyb_cls = [r for r in cls_rows if r["policy"] == "HybridRuleLinUCB"]
    c3_rows = [r for r in hyb_cls if r["semantic_class"] == "C3"]
    c3_non_strong = sum(
        int(r["pulls_bounded"]) + int(r["pulls_session"]) + int(r["pulls_eventually"])
        for r in c3_rows
    )
    audit.check_int("Hybrid[C3].NonStrongPulls", 0, c3_non_strong)

    for cls in ("C0", "C1"):
        sub = [r for r in hyb_cls if r["semantic_class"] == cls]
        tot_q = sum(int(r["queries"]) for r in sub)
        sess_q = sum(int(r["pulls_session"]) for r in sub)
        sess_pct = 100.0 * sess_q / max(1, tot_q)
        if sess_pct < 15.0:
            audit.passed += 1
        else:
            audit.failed += 1
            print(f"[MISMATCH] Hybrid[{cls}].SessionShare={sess_pct:.2f}% >= 15%")

    # 4. Verify Phase 1 zero-violation invariant in hybrid_summary.csv
    p1_rows = load_csv(RESULTS / "hybrid_summary.csv")
    for r in p1_rows:
        if r["policy"] in ("Strong+Validator", "RuleOnly", "HybridRuleLinUCB"):
            sec = int(r.get("security_breaches_total", r.get("security_breaches", 0)))
            integ = int(r.get("integrity_breaches_total", r.get("integrity_breaches", 0)))
            abt = int(r.get("aborts_total", r.get("aborts", 0)))
            audit.check_int(f"Phase1[{r['policy']}].violations", 0, sec + integ + abt)

    print(f"Audit completed: {audit.passed} checks PASSED, {audit.failed} FAILED.")
    if audit.failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()