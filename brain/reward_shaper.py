"""
Reward shaper for weighted-decision trace training.

Three reward components combined:
  r1: Financial reward   (weight 0.4)
  r2: Fraud reward       (weight 0.4)
  r3: Policy reward      (weight 0.2)

Hard overrides checked first to prevent reward hacking.
Multiple signals prevent the agent from gaming any single metric.
"""

import numpy as np

from env.grader import (
    breaches_policy,
    fraud_score,
    is_mortgage_mode,
    is_strong_fraud,
    risk_score,
)
from env.observation import LoanObservation

HIGH_FINANCIAL_RISK = 0.3  # risk_score below this is never approvable


def calculate_shaped_reward(
    obs: LoanObservation,
    action: str,
    task_level: str,
) -> float:
    """
    Calculate multi-component shaped reward for the final decision layer.

    Hard overrides are checked first and return immediately.
    Then three weighted components are combined and clipped.
    """
    # HARD OVERRIDES (check first, return immediately)
    if (is_strong_fraud(obs) or breaches_policy(obs)) and action == "APPROVE":
        return 0.0
    if risk_score(obs) < HIGH_FINANCIAL_RISK and action == "APPROVE":
        return 0.0

    # MORTGAGE_MODE shortcut
    if is_mortgage_mode(obs):
        return 1.0 if action == "APPROVE" else 0.0

    # THREE REWARD COMPONENTS
    r1 = _financial_reward(obs, action)     # weight 0.4
    r2 = _fraud_reward(obs, action)         # weight 0.4
    r3 = _policy_reward(obs, action)        # weight 0.2

    total = 0.4 * r1 + 0.4 * r2 + 0.2 * r3
    return float(np.clip(total, 0.0, 1.0))


def _financial_reward(obs: LoanObservation, action: str) -> float:
    """Reward based on financial risk assessment."""
    if is_mortgage_mode(obs):
        return 1.0 if action == "APPROVE" else 0.0

    if risk_score(obs) > 0.55:
        return 1.0 if action == "APPROVE" else 0.0
    else:
        return 1.0 if action == "REJECT" else 0.0


def _fraud_reward(obs: LoanObservation, action: str) -> float:
    """Reward based on fraud signal strength."""
    fs = fraud_score(obs)
    if is_strong_fraud(obs):
        return 1.0 if action == "REJECT" else 0.0
    elif fs == 1:
        return 0.5 if action == "REQUEST_MORE_INFO" else 0.0
    else:
        return 0.3 if action == "APPROVE" else 0.0


def _policy_reward(obs: LoanObservation, action: str) -> float:
    """Reward based on policy compliance."""
    violations = 0
    if breaches_policy(obs):
        violations += 1

    threshold = 0.6 if obs.customer_score >= 0.8 else 0.5
    if (
        (obs.existing_debt + obs.loan_amount)
        / max(obs.income * obs.loan_term, 1)
    ) >= threshold:
        violations += 1

    if obs.loan_amount > 10 * obs.income:
        violations += 1

    if violations > 0:
        return 1.0 if action == "REJECT" else 0.0
    return 1.0 if action == "APPROVE" else 0.0
