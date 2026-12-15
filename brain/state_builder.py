"""
State builder for the weighted decision engine.

Converts the raw observation, council vote result, and
portfolio health into a normalized 31-dimensional float32
state vector for the final decision layer.

Dimensions:
  [0-13]  14 financial features (normalized)
  [14-17]  4 behavioral features, KYC status included
  [18-20]  3 council vote encodings
  [21]     1 confidence average
  [22]     1 unanimity flag
  [23]     1 fraud score signal
  [24-29]  6 portfolio features
  [30]     1 dissent signal

Every feature is clipped to [0, 1], so out-of-range applicants cannot push the
weight network far outside the inputs it was trained on.
"""

from collections import deque

import numpy as np

from agents.voting import VoteResult
from env.observation import LoanObservation


STATE_DIM = 31


class PortfolioState:
    """
    Tracks portfolio-level health across episodes.
    Persists within one env instance.
    Resets only when env is re-instantiated.
    """

    def __init__(self):
        self.total_approved: int = 0
        self.total_rejected: int = 0
        self.total_reviewed: int = 0
        self.total_defaults: int = 0
        self.current_capital: float = 1_000_000.0
        self.progress: float = 0.0           # share of the queue already decided
        self.info_requested: bool = False    # documents already verified once
        self.reward_window: deque = deque(maxlen=10)

    @property
    def avg_reward_last_10(self) -> float:
        """Average reward over the last 10 episodes."""
        if not self.reward_window:
            return 0.0
        return float(np.mean(list(self.reward_window)))

    @property
    def total_decisions(self) -> int:
        return self.total_approved + self.total_rejected + self.total_reviewed

    def update(self, action: str, reward: float) -> None:
        """Update portfolio stats after a decision."""
        if action == "APPROVE":
            self.total_approved += 1
        elif action == "REJECT":
            self.total_rejected += 1
        else:
            self.total_reviewed += 1
        self.reward_window.append(reward)


def build_state_vector(
    obs: LoanObservation,
    council_result: VoteResult,
    portfolio: PortfolioState,
) -> np.ndarray:
    """
    Build the normalized STATE_DIM state vector
    for the final decision engine.
    """
    ACTION_ENC = {
        "APPROVE": 1.0,
        "REQUEST_MORE_INFO": 0.5,
        "REJECT": 0.0,
    }

    # ── Financial features (14 values) ───────────────────
    financial = [
        (obs.income - 30000) / 170000,
        (obs.credit_score - 300) / 550,
        obs.employment_years / 40,
        (obs.loan_amount - 50000) / 450000,
        obs.mortgage_value / 700000,
        obs.loan_term / 30,
        obs.existing_debt / 200000,
        (obs.age - 18) / 47,
        (obs.monthly_expenses - 5000) / 75000,
        obs.num_dependents / 8,
        obs.previous_defaults / 5,
        float(obs.gst_registered),
        obs.itr_filed_years / 20,
        obs.customer_score,
    ]

    # ── Behavioral features (4 values) ───────────────────
    behavioral = [
        obs.spending_volatility,
        obs.loan_purpose_clarity,
        obs.application_consistency,
        {"VERIFIED": 1.0, "PENDING": 0.5, "FAILED": 0.0}[obs.bank_kyc_status],
    ]

    # ── Council vote encodings (3 values) ────────────────
    council_votes = [
        ACTION_ENC.get(
            council_result.vote_breakdown.get("RiskAgent", "REJECT"),
            0.0,
        ),
        ACTION_ENC.get(
            council_result.vote_breakdown.get("FraudAgent", "REJECT"),
            0.0,
        ),
        ACTION_ENC.get(
            council_result.vote_breakdown.get("PolicyAgent", "REJECT"),
            0.0,
        ),
    ]

    # ── Confidence average (1 value) ─────────────────────
    conf = [council_result.confidence_average]

    # ── Unanimity flag (1 value) ─────────────────────────
    unanimous = [float(council_result.was_unanimous)]

    # ── Fraud score signal (1 value) ─────────────────────
    fraud_score_val = 0.0
    for r in council_result.all_sub_reports:
        if r.agent_name == "PatternChecker":
            for flag in r.key_flags:
                if "fraud_score:" in flag:
                    try:
                        fraud_score_val = (
                            float(
                                flag.split(":")[1]
                                .split("/")[0]
                                .strip()
                            )
                            / 3.0
                        )
                    except (ValueError, IndexError):
                        pass
    fraud_signal = [fraud_score_val]

    # ── Portfolio features (6 values) ─────────────
    portfolio_features = [
        min(portfolio.total_approved / 100, 1.0),
        min(
            portfolio.total_defaults / max(portfolio.total_approved, 1),
            1.0,
        ),
        min(portfolio.current_capital / 1_000_000, 1.0),
        float(np.clip(portfolio.avg_reward_last_10, -1, 1)) * 0.5
        + 0.5,
        portfolio.progress,
        float(portfolio.info_requested),
    ]

    # ── Dissent signal (1 value) ─────────────────────────
    dissent_signal = [
        1.0 if council_result.dissent_log else 0.0
    ]

    # TOTAL: 14 + 4 + 3 + 1 + 1 + 1 + 6 + 1 = STATE_DIM
    state = (
        financial
        + behavioral
        + council_votes
        + conf
        + unanimous
        + fraud_signal
        + portfolio_features
        + dissent_signal
    )

    return np.clip(np.array(state, dtype=np.float32), 0.0, 1.0)
