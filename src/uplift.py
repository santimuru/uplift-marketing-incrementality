from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PolicyResult:
    recommended_treatment: np.ndarray
    expected_value: np.ndarray
    expected_value_control: np.ndarray
    expected_uplift: np.ndarray


def empirical_propensity(t: np.ndarray) -> dict[str, float]:
    values, counts = np.unique(t, return_counts=True)
    total = counts.sum()
    return {str(v): float(c) / float(total) for v, c in zip(values, counts)}


def doubly_robust_policy_value(
    *,
    y: np.ndarray,
    t_obs: np.ndarray,
    t_policy: np.ndarray,
    mu_hat: Callable[[np.ndarray, str], np.ndarray],
    prop: dict[str, float],
) -> float:
    """
    Doubly-robust estimate of E[Y(policy(X))].
    Assumes randomized assignment with propensity prop[t] (constant).
    """
    n = y.shape[0]
    base = np.empty(n, dtype=float)
    corr = np.zeros(n, dtype=float)

    for treatment in np.unique(t_policy):
        treatment = str(treatment)
        idx = t_policy == treatment
        base[idx] = mu_hat(np.where(idx)[0], treatment)

    for treatment in np.unique(t_obs):
        treatment = str(treatment)
        p = prop.get(treatment)
        if not p:
            continue
        idx = t_obs == treatment
        corr[idx] = (t_policy[idx] == treatment).astype(float) * (y[idx] - mu_hat(np.where(idx)[0], treatment)) / p

    return float(np.mean(base + corr))


def uplift_curve_dr(
    *,
    y: np.ndarray,
    t_obs: np.ndarray,
    t_rec: np.ndarray,
    uplift_score: np.ndarray,
    mu_hat: Callable[[np.ndarray, str], np.ndarray],
    prop: dict[str, float],
    quantiles: int = 20,
) -> pd.DataFrame:
    """
    Build an uplift/value curve by targeting the top-q% customers according to uplift_score.
    For the targeted group: apply recommended treatment (t_rec). Others: control inferred from t_rec baseline.
    """
    if quantiles < 5:
        raise ValueError("quantiles must be >= 5")

    order = np.argsort(-uplift_score)  # descending
    y_o = y[order]
    t_obs_o = t_obs[order]
    t_rec_o = t_rec[order]

    # Heuristic: choose the most frequent label among recommended as "control" if present, else first unique.
    # The calling code should pass t_rec with explicit control label for non-targeted.
    rows = []
    n = y.shape[0]
    for q in range(1, quantiles + 1):
        k = int(np.ceil(n * q / quantiles))
        t_policy = np.array(["No E-Mail"] * n, dtype=object)
        t_policy[:k] = t_rec_o[:k]
        value = doubly_robust_policy_value(
            y=y_o,
            t_obs=t_obs_o,
            t_policy=t_policy,
            mu_hat=mu_hat,
            prop=prop,
        )
        rows.append({"target_frac": k / n, "policy_value": value})
    return pd.DataFrame(rows)

