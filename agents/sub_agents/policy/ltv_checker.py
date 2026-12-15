"""
P3: LTV Checker Sub-Agent.

Rule-based. Zero API calls.
Evaluates: mortgage_value, loan_amount, existing_debt.
Checks Loan-to-Value ratio for secured loans.
"""

from typing import List

from agents.sub_agents.risk.credit_analyst import SubAgentReport
from env.observation import LoanObservation


class LTVCheckerAgent:
    """
    Evaluates Loan-to-Value (LTV) ratio to assess
    collateral adequacy for the requested loan.
    """

    def analyze(self, obs: LoanObservation) -> SubAgentReport:
        flags: List[str] = []
        if obs.mortgage_value == 0:
            flags.append("unsecured_no_collateral")
            return SubAgentReport(
                agent_name="LTVChecker", recommendation="REVIEW", confidence=0.7,
                reasoning="No collateral provided. Loan is unsecured.", key_flags=flags
            )
        ltv = obs.loan_amount / obs.mortgage_value
        if ltv > 0.9:
            flags.append(f"ltv_{ltv:.2f}")
            return SubAgentReport(
                agent_name="LTVChecker", recommendation="REJECT", confidence=0.85,
                reasoning=f"LTV ratio {ltv:.2f} exceeds 90% threshold.", key_flags=flags
            )
        flags.append(f"ltv_{ltv:.2f}")
        return SubAgentReport(
            agent_name="LTVChecker", recommendation="APPROVE", confidence=0.9,
            reasoning=f"LTV ratio {ltv:.2f} is acceptable.", key_flags=flags
        )
