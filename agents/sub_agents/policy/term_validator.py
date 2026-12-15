"""
P2: Term Validator Sub-Agent.

Rule-based. Zero API calls.
Evaluates: loan_term, loan_amount, income.
Validates loan term reasonableness and EMI affordability.
"""

from typing import List

from agents.sub_agents.risk.credit_analyst import SubAgentReport
from env.observation import LoanObservation


class TermValidatorAgent:
    """
    Validates that the loan term is reasonable given
    the loan amount and applicant income.
    """

    def analyze(self, obs: LoanObservation) -> SubAgentReport:
        flags: List[str] = []
        if obs.loan_term > 25:
            flags.append("term_exceeds_25yr_limit")
            return SubAgentReport(
                agent_name="TermValidator", recommendation="REJECT", confidence=1.0,
                reasoning=f"Loan term {obs.loan_term}yr exceeds maximum 25-year limit.", key_flags=flags
            )
        monthly_install = obs.loan_amount / (obs.loan_term * 12)
        monthly_income = obs.income / 12
        if monthly_install > 0.5 * monthly_income:
            flags.append("emi_gt_50pct_income")
            return SubAgentReport(
                agent_name="TermValidator", recommendation="REVIEW", confidence=0.65,
                reasoning=f"EMI {monthly_install:.0f} exceeds 50% of monthly income {monthly_income:.0f}.", key_flags=flags
            )
        flags.append(f"emi_pct_{monthly_install / max(monthly_income, 1) * 100:.1f}")
        return SubAgentReport(
            agent_name="TermValidator", recommendation="APPROVE", confidence=0.85,
            reasoning=f"Loan term {obs.loan_term}yr is reasonable for EMI.", key_flags=flags
        )
