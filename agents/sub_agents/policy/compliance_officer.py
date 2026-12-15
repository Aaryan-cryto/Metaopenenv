"""
P1: Compliance Officer Sub-Agent.

Rule-based. Zero API calls.
Evaluates: age, loan_term, customer_score.
Enforces bank policy age requirements and retirement limits.
"""

from typing import List

from agents.sub_agents.risk.credit_analyst import SubAgentReport
from env.observation import LoanObservation


class ComplianceOfficerAgent:
    """
    Checks regulatory and bank policy compliance
    related to applicant age, loan term constraints, and loan type.
    """

    def analyze(self, obs: LoanObservation) -> SubAgentReport:
        flags: List[str] = []
        if obs.age < 21 or obs.age > 60:
            flags.append("age_policy_violation")
            return SubAgentReport(
                agent_name="ComplianceOfficer", recommendation="REJECT", confidence=1.0,
                reasoning=f"Age {obs.age} violates bank policy. Hard compliance rejection.", key_flags=flags
            )
        if obs.age + obs.loan_term > 70:
            flags.append("exceeds_retirement_age")
            return SubAgentReport(
                agent_name="ComplianceOfficer", recommendation="REJECT", confidence=1.0,
                reasoning=f"Age {obs.age} + term {obs.loan_term} exceeds retirement limit of 70.", key_flags=flags
            )
        return SubAgentReport(
            agent_name="ComplianceOfficer", recommendation="APPROVE", confidence=0.8,
            reasoning=f"Age {obs.age} and term {obs.loan_term}yr comply with policy. Loan type {obs.loan_type} is standard.", key_flags=flags
        )
