"""Layer 5a — Beta-Binomial confidence calibration.

For each scope (a component, a repair template, a retrieval source) we keep a
Beta(alpha, beta) posterior over "the probability that a suggestion of this kind
gets accepted". Start at Beta(1,1) — a uniform prior, i.e. total ignorance.
Every acceptance does alpha += 1, every rejection beta += 1; an edit counts as a
half-acceptance because the engineer kept the idea and changed the details.

Posterior mean = alpha / (alpha + beta) is the calibrated confidence, and the
95% credible interval width shows how much evidence sits behind it. This is
exact Bayesian inference for a Bernoulli likelihood, it converges usefully
within tens of observations, and the tightening distributions plot beautifully.

This is the honest replacement for the report's PPO claim: PPO needs tens of
thousands of interactions, we have hundreds. Bandits and Bayesian updating are
the sample-efficient members of the same family.
"""
from __future__ import annotations

from dataclasses import dataclass

ACTION_REWARD = {"accept": 1.0, "edit": 0.5, "reject": 0.0}


@dataclass
class BetaPosterior:
    alpha: float = 1.0
    beta: float = 1.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def observations(self) -> int:
        return int(round(self.alpha + self.beta - 2))

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    def credible_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Exact interval via the Beta ppf; a normal approximation if SciPy is
        unavailable (it is only used for the calibration plot)."""
        try:
            from scipy.stats import beta as beta_dist  # noqa: PLC0415

            lo = (1 - level) / 2
            return (
                round(float(beta_dist.ppf(lo, self.alpha, self.beta)), 4),
                round(float(beta_dist.ppf(1 - lo, self.alpha, self.beta)), 4),
            )
        except Exception:
            sd = self.variance**0.5
            return (round(max(0.0, self.mean - 1.96 * sd), 4),
                    round(min(1.0, self.mean + 1.96 * sd), 4))

    def update(self, action: str) -> "BetaPosterior":
        reward = ACTION_REWARD.get(action, 0.0)
        self.alpha += reward
        self.beta += 1.0 - reward
        return self

    def as_dict(self) -> dict:
        lo, hi = self.credible_interval()
        return {
            "alpha": round(self.alpha, 3),
            "beta": round(self.beta, 3),
            "mean": round(self.mean, 4),
            "observations": self.observations,
            "ci95": [lo, hi],
        }


def brier_score(pairs: list[tuple[float, int]]) -> float:
    """Mean squared error between predicted confidence and the observed outcome.
    Lower is better; this is the number that proves calibration improved."""
    if not pairs:
        return 0.0
    return round(sum((p - o) ** 2 for p, o in pairs) / len(pairs), 4)


def reliability_bins(pairs: list[tuple[float, int]], bins: int = 5) -> list[dict]:
    """Reliability diagram data: predicted confidence vs observed accept rate."""
    out = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        subset = [o for p, o in pairs if lo <= p < hi or (i == bins - 1 and p == 1.0)]
        out.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "predicted": round((lo + hi) / 2, 3),
                "observed": round(sum(subset) / len(subset), 4) if subset else None,
                "count": len(subset),
            }
        )
    return out
