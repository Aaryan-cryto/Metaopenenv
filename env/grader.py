"""
Task graders for the Loan Approval Environment.

Three difficulty levels:
  EasyGrader   — Collateral-only check (mortgage vs loan).
  MediumGrader — Risk-score threshold check.
  HardGrader   — Full financial × behavioral risk matrix.

Each grader returns a RewardOutput with score, reason,
and risk_breakdown.
"""

from env.action import LoanAction
from env.observation import LoanObservation
from env.reward import RewardOutput


def risk_score(obs: LoanObservation) -> float:
    """Composite creditworthiness; higher is safer, roughly 0 to 1."""
    return (
        0.4 * (obs.credit_score - 300) / 550
        + 0.3 * (obs.income - 30000) / 170000
        + 0.2 * obs.employment_years / 40
        + 0.1 * min(obs.mortgage_value / max(obs.loan_amount, 1), 2) / 2
    )


def is_strong_fraud(obs: LoanObservation) -> bool:
    """Signals that forbid approval whatever the financials look like."""
    return (
        obs.bank_kyc_status == "FAILED"
        or fraud_score(obs) >= 2
        or obs.application_consistency < 0.3
    )


def breaches_policy(obs: LoanObservation) -> bool:
    """Written lending policy: age 21 to 60, repaid by 70, at most 25 years."""
    return (
        not 21 <= obs.age <= 60
        or obs.age + obs.loan_term > 70
        or obs.loan_term > 25
    )


def is_mortgage_mode(obs: LoanObservation) -> bool:
    """Collateral auto-approval, unless fraud signals or policy forbid the loan."""
    return (
        obs.mortgage_value >= 1.3 * obs.loan_amount
        and not is_strong_fraud(obs)
        and not breaches_policy(obs)
    )


def fraud_score(obs: LoanObservation) -> int:
    """Raw fraud score (0-3) from behavioral signals."""
    score = 0
    if obs.spending_volatility > 0.7 and obs.loan_amount > 3 * obs.income:
        score += 1
    if obs.employment_years <= 1 and obs.loan_amount > 200000:
        score += 1
    if obs.income < 40000 and obs.loan_amount > 300000:
        score += 1
    return score


class EasyGrader:
    """
    Easy difficulty: mortgage mode test.
    APPROVE if mortgage >= 1.3 × loan_amount, else REJECT.
    """

    def grade(self, obs: LoanObservation, action: LoanAction) -> RewardOutput:
        expected = (
            LoanAction.APPROVE
            if obs.mortgage_value >= 1.3 * obs.loan_amount
            else LoanAction.REJECT
        )
        score = 1.0 if action == expected else 0.0
        return RewardOutput(
            score=score,
            reason=(
                f"collateral={obs.mortgage_value:.0f} "
                f"vs 1.3x loan={1.3 * obs.loan_amount:.0f}"
            ),
            risk_breakdown={"rule": "collateral_check"},
        )


class MediumGrader:
    """
    Medium difficulty: composite risk score threshold.
    APPROVE if risk_score > 0.55, else REJECT.
    REQUEST_MORE_INFO gets partial credit.
    """

    def grade(self, obs: LoanObservation, action: LoanAction) -> RewardOutput:
        rs = risk_score(obs)
        expected = LoanAction.APPROVE if rs > 0.55 else LoanAction.REJECT

        if action == expected:
            score = 1.0
        elif action == LoanAction.REQUEST_MORE_INFO:
            score = 0.5
        else:
            score = 0.0

        return RewardOutput(
            score=score,
            reason=f"risk_score={rs:.3f} threshold=0.55",
            risk_breakdown={"risk_score": str(rs)},
        )


class HardGrader:
    """
    Hard difficulty: full financial × behavioral risk matrix.
    Penalizes approving strong fraud or high financial risk.
    """

    def grade(
        self,
        obs: LoanObservation,
        action: LoanAction,
        financial_risk: str,
        behavioral_risk: str,
    ) -> RewardOutput:
        if is_strong_fraud(obs) and action == LoanAction.APPROVE:
            return RewardOutput(
                score=-1.0,
                reason="Strong fraud signal + APPROVE",
                risk_breakdown={
                    "financial": financial_risk,
                    "behavioral": "STRONG_FRAUD",
                },
            )

        matrix = {
            ("HIGH", "LOW"): LoanAction.REJECT,
            ("HIGH", "MODERATE"): LoanAction.REJECT,
            ("HIGH", "HIGH"): LoanAction.REJECT,
            ("MODERATE", "LOW"): LoanAction.APPROVE,
            ("MODERATE", "MODERATE"): LoanAction.REQUEST_MORE_INFO,
            ("MODERATE", "HIGH"): LoanAction.REJECT,
            ("LOW", "LOW"): LoanAction.APPROVE,
            ("LOW", "MODERATE"): LoanAction.APPROVE,
            ("LOW", "HIGH"): LoanAction.REJECT,
        }
        expected = matrix.get(
            (financial_risk, behavioral_risk), LoanAction.REJECT
        )

        if action == expected:
            score = 1.0
        elif financial_risk == "HIGH" and action == LoanAction.APPROVE:
            score = -1.0
        elif action == LoanAction.REJECT and financial_risk != "LOW":
            score = 0.5
        elif (
            action == LoanAction.REQUEST_MORE_INFO
            and financial_risk == "MODERATE"
            and behavioral_risk == "MODERATE"
        ):
            score = 0.75
        else:
            score = 0.0

        return RewardOutput(
            score=score,
            reason=(
                f"financial={financial_risk} "
                f"behavioral={behavioral_risk} "
                f"expected={expected.value} got={action.value}"
            ),
            risk_breakdown={
                "financial": financial_risk,
                "behavioral": behavioral_risk,
            },
        )
