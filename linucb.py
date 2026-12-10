"""Pure-stdlib Disjoint LinUCB contextual bandit with safety-action masking
and hybrid controller wrapper for RAG consistency selection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from semantic_policy import (
    CLASS_ORDER,
    DocumentDependency,
    SafetyDecision,
    SafetyRuleEngine,
    SemanticRequest,
)


DEFAULT_ACTIONS: tuple[str, ...] = ("Eventually", "Session", "Bounded", "Strong")


def _validate_vector(values: Sequence[float], expected_dim: int, name: str) -> list[float]:
    if len(values) != expected_dim:
        raise ValueError(f"{name} must have length {expected_dim}, got {len(values)}")
    result: list[float] = []
    for item in values:
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"{name} must contain only finite numbers")
        result.append(val)
    return result


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _mat_vec(matrix: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    return [_dot(row, vec) for row in matrix]


def extract_context_features(
    semantic_class: str,
    query_intent: str,
    update_intensity: float,
    observed_global_lag_ms: float,
    observed_session_lag_ms: float,
    freshness_budget_ms: float,
    hard_freshness_constraint: bool,
) -> tuple[float, ...]:
    """Build a 12-dimensional pre-retrieval context vector x in R^12.

    All inputs represent attributes observable before executing the query in Milvus.
    """
    if semantic_class not in CLASS_ORDER:
        raise ValueError(f"Unknown semantic class: {semantic_class}")

    return (
        1.0,  # bias term
        1.0 if semantic_class == "C0" else 0.0,
        1.0 if semantic_class == "C1" else 0.0,
        1.0 if semantic_class == "C2" else 0.0,
        1.0 if semantic_class == "C3" else 0.0,
        1.0 if query_intent == "latest" else 0.0,
        1.0 if query_intent == "historical" else 0.0,
        max(0.0, min(1.0, float(update_intensity))),
        min(1.0, max(0.0, float(observed_global_lag_ms)) / 100.0),
        min(1.0, max(0.0, float(observed_session_lag_ms)) / 100.0),
        min(1.0, max(0.0, float(freshness_budget_ms)) / 250.0),
        1.0 if hard_freshness_constraint else 0.0,
    )


CONTEXT_FEATURE_DIM = 12


@dataclass
class _ArmState:
    a_inv: list[list[float]]
    b: list[float]
    pulls: int = 0


class DisjointLinUCB:
    """Disjoint LinUCB using Sherman-Morrison O(d^2) inverse updates.

    Maintains A_a^{-1} and b_a per arm without third-party dependencies.
    Action selection strictly respects the caller-supplied `allowed_actions` mask.
    """

    def __init__(
        self,
        actions: Sequence[str] = DEFAULT_ACTIONS,
        feature_dim: int = CONTEXT_FEATURE_DIM,
        alpha: float = 0.5,
        regularization: float = 1.0,
        min_pulls_per_arm: int = 0,
    ) -> None:
        if not actions:
            raise ValueError("actions must be a non-empty sequence")
        if len(set(actions)) != len(actions):
            raise ValueError("actions must not contain duplicates")
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError("alpha must be finite and non-negative")
        if not math.isfinite(regularization) or regularization <= 0.0:
            raise ValueError("regularization must be finite and positive")
        if min_pulls_per_arm < 0:
            raise ValueError("min_pulls_per_arm must be non-negative")

        self.actions: tuple[str, ...] = tuple(actions)
        self.feature_dim: int = feature_dim
        self.alpha: float = float(alpha)
        self.regularization: float = float(regularization)
        self.min_pulls_per_arm: int = int(min_pulls_per_arm)

        inv_reg = 1.0 / self.regularization
        self._arms: dict[str, _ArmState] = {}
        for action in self.actions:
            identity_scaled = [
                [inv_reg if i == j else 0.0 for j in range(feature_dim)]
                for i in range(feature_dim)
            ]
            self._arms[action] = _ArmState(
                a_inv=identity_scaled,
                b=[0.0] * feature_dim,
            )

    def _validate_allowed(self, allowed_actions: Sequence[str] | None) -> tuple[str, ...]:
        if allowed_actions is None:
            return self.actions
        if not allowed_actions:
            raise ValueError("allowed_actions must be non-empty")
        unknown = [a for a in allowed_actions if a not in self._arms]
        if unknown:
            raise ValueError(f"Unknown allowed actions: {unknown}")
        return tuple(allowed_actions)

    def score_actions(
        self,
        context: Sequence[float],
        allowed_actions: Sequence[str] | None = None,
    ) -> dict[str, float]:
        """Compute UCB score p_a(x) = theta_a^T x + alpha * sqrt(x^T A_a^{-1} x)."""
        x = _validate_vector(context, self.feature_dim, "context")
        candidates = self._validate_allowed(allowed_actions)

        scores: dict[str, float] = {}
        for action in candidates:
            state = self._arms[action]
            theta = _mat_vec(state.a_inv, state.b)
            mean_est = _dot(theta, x)
            a_inv_x = _mat_vec(state.a_inv, x)
            variance = max(0.0, _dot(x, a_inv_x))
            scores[action] = mean_est + self.alpha * math.sqrt(variance)
        return scores

    def select_action(
        self,
        context: Sequence[float],
        allowed_actions: Sequence[str] | None = None,
    ) -> str:
        """Select the highest-UCB action exclusively from `allowed_actions`.

        Ties break deterministically by preserving the order of `allowed_actions`.
        """
        candidates = self._validate_allowed(allowed_actions)
        if self.min_pulls_per_arm > 0:
            for action in candidates:
                if self._arms[action].pulls < self.min_pulls_per_arm:
                    return action
        scores = self.score_actions(context, candidates)

        best_action = candidates[0]
        best_score = scores[best_action]
        for action in candidates[1:]:
            if scores[action] > best_score:
                best_score = scores[action]
                best_action = action
        return best_action

    def update(self, action: str, context: Sequence[float], reward: float) -> None:
        """Update arm parameters via Sherman-Morrison rank-1 inverse update."""
        if action not in self._arms:
            raise ValueError(f"Unknown action: {action}")
        if not math.isfinite(reward):
            raise ValueError("reward must be finite")

        x = _validate_vector(context, self.feature_dim, "context")
        state = self._arms[action]

        # u = A^{-1} x, denom = 1 + x^T u
        u = _mat_vec(state.a_inv, x)
        denom = 1.0 + _dot(x, u)
        if denom <= 0.0:
            raise ArithmeticError("Numerical instability in Sherman-Morrison denominator")

        inv_denom = 1.0 / denom
        for i in range(self.feature_dim):
            ui_scaled = u[i] * inv_denom
            row = state.a_inv[i]
            for j in range(self.feature_dim):
                row[j] -= ui_scaled * u[j]

        for i in range(self.feature_dim):
            state.b[i] += reward * x[i]

        state.pulls += 1

    def arm_pulls(self) -> dict[str, int]:
        return {action: state.pulls for action, state in self._arms.items()}

    def get_arm_inverse(self, action: str) -> list[list[float]]:
        """Return a defensive copy of A_a^{-1} (useful for testing/inspection)."""
        if action not in self._arms:
            raise ValueError(f"Unknown action: {action}")
        return [row[:] for row in self._arms[action].a_inv]


class HybridConsistencyController:
    """Hybrid controller combining deterministic SafetyRuleEngine masking
    with contextual LinUCB selection over safe consistency policies only.
    """

    def __init__(
        self,
        safety_engine: SafetyRuleEngine | None = None,
        bandit: DisjointLinUCB | None = None,
    ) -> None:
        self.safety_engine = safety_engine or SafetyRuleEngine()
        self.bandit = bandit or DisjointLinUCB()

    def select_policy(
        self,
        request: SemanticRequest,
        documents: Sequence[DocumentDependency],
        context: Sequence[float],
    ) -> tuple[SafetyDecision, str]:
        decision = self.safety_engine.evaluate(request, documents)
        chosen = self.bandit.select_action(
            context,
            allowed_actions=decision.allowed_policies,
        )
        # Defense-in-depth invariant: bandit output can never escape safety mask.
        if chosen not in decision.allowed_policies:
            raise RuntimeError(
                f"Safety invariant violated: {chosen} not in {decision.allowed_policies}"
            )
        return decision, chosen

    def update(self, policy: str, context: Sequence[float], reward: float) -> None:
        self.bandit.update(policy, context, reward)