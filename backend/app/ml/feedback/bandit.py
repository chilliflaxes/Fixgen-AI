"""Layer 5b — LinUCB contextual bandit for candidate reranking.

When k candidate patches exist, which one goes first? Context = the bug's
feature vector, arms = repair templates, reward = the engineer accepted (1),
edited (0.5) or rejected (0). LinUCB balances exploitation (show what usually
works for this kind of bug) against exploration (occasionally surface a
different template so we learn about it).

A bandit is a one-step MDP, so this is legitimately reinforcement learning — and
unlike PPO it converges within the few hundred interactions a human feedback
loop can realistically produce.
"""
from __future__ import annotations

import numpy as np


class LinUCBArm:
    def __init__(self, arm: str, d: int, alpha: float = 0.6):
        self.arm = arm
        self.d = d
        self.alpha = alpha
        self.A = np.identity(d)
        self.b = np.zeros(d)
        self.pulls = 0
        self.rewards = 0.0

    # ---- persistence -----------------------------------------------------
    def to_state(self) -> dict:
        return {
            "arm": self.arm,
            "a_matrix": self.A.tolist(),
            "b_vector": self.b.tolist(),
            "pulls": self.pulls,
            "rewards": self.rewards,
        }

    @classmethod
    def from_state(cls, state: dict, alpha: float = 0.6) -> "LinUCBArm":
        A = np.asarray(state["a_matrix"], dtype="float64")
        arm = cls(state["arm"], A.shape[0], alpha)
        arm.A = A
        arm.b = np.asarray(state["b_vector"], dtype="float64")
        arm.pulls = int(state.get("pulls", 0))
        arm.rewards = float(state.get("rewards", 0.0))
        return arm

    # ---- algorithm -------------------------------------------------------
    def theta(self) -> np.ndarray:
        return np.linalg.solve(self.A, self.b)

    def ucb(self, context: np.ndarray) -> float:
        x = np.asarray(context, dtype="float64").reshape(-1)
        A_inv = np.linalg.inv(self.A)
        mean = float(self.theta() @ x)
        bonus = self.alpha * float(np.sqrt(x @ A_inv @ x))
        return mean + bonus

    def update(self, context: np.ndarray, reward: float) -> None:
        x = np.asarray(context, dtype="float64").reshape(-1)
        self.A += np.outer(x, x)
        self.b += reward * x
        self.pulls += 1
        self.rewards += reward


class LinUCB:
    def __init__(self, arms: list[str], d: int, alpha: float = 0.6):
        self.d = d
        self.alpha = alpha
        self.arms: dict[str, LinUCBArm] = {a: LinUCBArm(a, d, alpha) for a in arms}

    def ensure_arm(self, arm: str) -> LinUCBArm:
        if arm not in self.arms:
            self.arms[arm] = LinUCBArm(arm, self.d, self.alpha)
        return self.arms[arm]

    def rank(self, context: np.ndarray, candidate_arms: list[str]) -> list[tuple[str, float]]:
        scored = [(a, self.ensure_arm(a).ucb(context)) for a in candidate_arms]
        return sorted(scored, key=lambda kv: -kv[1])

    def update(self, arm: str, context: np.ndarray, reward: float) -> None:
        self.ensure_arm(arm).update(context, reward)

    def stats(self) -> list[dict]:
        return [
            {
                "arm": a.arm,
                "pulls": a.pulls,
                "mean_reward": round(a.rewards / a.pulls, 4) if a.pulls else None,
            }
            for a in sorted(self.arms.values(), key=lambda x: -x.pulls)
        ]
