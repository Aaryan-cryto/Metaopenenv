"""
Policy Agent - Head Agent (Level 2).

Chief Policy Officer. Default model: Keva1ya/mistral-risk-model.
Consumes: ComplianceOfficer + TermValidator + LTVChecker reports.
Prompt receives broader application context.

This agent uses policy judgment rather than rigid hard-coded
gates. On any exception, it falls back to a soft synthesis
of sub-agent signals instead of deterministic rejection rules.
"""

import logging
from typing import List, Optional

from agents.council.llm import RESPONSE_FORMAT, HeadLLM, format_reports
from agents.council.risk_agent import HeadAgentVote
from agents.sub_agents.risk.credit_analyst import SubAgentReport
from env.action import LoanAction
from env.observation import LoanObservation

logger = logging.getLogger(__name__)


class PolicyAgent:
    """
    Chief Policy Officer head agent.
    Synthesizes reports from 3 policy sub-agents using Keva1ya/mistral-risk-model.
    Falls back to a soft aggregation policy judgment on failure.
    """

    def __init__(self, llm: Optional[HeadLLM] = None):
        self.llm = llm

    def build_prompt(
        self, obs: LoanObservation, sub_reports: List[SubAgentReport]
    ) -> str:
        """Prompt used both at inference and by the GRPO trainer."""
        return (
            f"Evaluate policy suitability using holistic judgment.\n"
            f"Weigh the policy sub-agent reports together with the full applicant context.\n\n"
            f"Sub-Agent Reports:\n{format_reports(sub_reports)}\n\n"
            f"Applicant Data: Age {obs.age}, Loan Term {obs.loan_term}yr, "
            f"Loan Amount {obs.loan_amount:.0f}, Income {obs.income:.0f}, "
            f"Existing Debt {obs.existing_debt:.0f}, Mortgage Value {obs.mortgage_value:.0f}, "
            f"Employment Years {obs.employment_years}, Monthly Expenses {obs.monthly_expenses:.0f}, "
            f"Dependents {obs.num_dependents}, Previous Defaults {obs.previous_defaults}, "
            f"GST Registered {obs.gst_registered}, ITR Filed Years {obs.itr_filed_years}, "
            f"Customer Score {obs.customer_score:.2f}, Loan Type {obs.loan_type}\n\n"
            f"{RESPONSE_FORMAT}"
        )

    def evaluate(
        self,
        obs: LoanObservation,
        sub_reports: List[SubAgentReport],
        dissent_context: str,
    ) -> HeadAgentVote:
        """
        Synthesize policy sub-agent reports into a single vote.
        Uses the configured HuggingFace model with soft aggregation fallback.
        """
        if self.llm is None:
            return self._fallback(sub_reports)

        try:
            decision, confidence, reasoning = self.llm.ask(
                self.build_prompt(obs, sub_reports)
            )

            return HeadAgentVote(
                agent_name="PolicyAgent",
                decision=decision,
                reasoning=reasoning,
                confidence=confidence,
                sub_agent_reports=sub_reports,
                source="llm",
            )

        except Exception as exc:
            logger.warning("PolicyAgent LLM failed, using rules: %s", type(exc).__name__)
            return self._fallback(sub_reports)

    def _fallback(self, sub_reports: List[SubAgentReport]) -> HeadAgentVote:
        """
        Soft policy aggregation fallback.
        Uses confidence-weighted sub-agent synthesis rather than
        deterministic hard-rule enforcement.
        """
        score_map = {
            "APPROVE": 1.0,
            "REVIEW": 0.0,
            "REJECT": -1.0,
        }
        total_weight = sum(max(report.confidence, 0.0) for report in sub_reports)
        weighted_score = sum(
            score_map.get(report.recommendation, 0.0)
            * max(report.confidence, 0.0)
            for report in sub_reports
        )

        if total_weight <= 1e-8:
            decision = LoanAction.REQUEST_MORE_INFO
            confidence = 0.5
            reasoning = (
                "Fallback: Policy evidence is insufficient, so requesting more "
                "information instead of applying a rigid rule-based decision."
            )
        else:
            normalized_score = weighted_score / total_weight
            avg_confidence = total_weight / max(len(sub_reports), 1)

            if normalized_score >= 0.35:
                decision = LoanAction.APPROVE
            elif normalized_score <= -0.35:
                decision = LoanAction.REJECT
            else:
                decision = LoanAction.REQUEST_MORE_INFO

            confidence = max(0.45, min(0.9, avg_confidence))
            reasoning = (
                "Fallback: Soft policy synthesis of sub-agent signals produced "
                f"a normalized score of {normalized_score:.2f}, leading to "
                f"{decision.value} without rigid hard-rule enforcement."
            )

        return HeadAgentVote(
            agent_name="PolicyAgent",
            decision=decision,
            reasoning=reasoning,
            confidence=confidence,
            sub_agent_reports=sub_reports,
        )
