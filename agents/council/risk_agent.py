"""
Risk Agent — Head Agent (Level 2).

Chief Risk Officer. Default model: Keva1ya/qwen-risk-merged.
Consumes: CreditAnalyst + IncomeVerifier + DebtAnalyzer reports.
Prompt receives: financial fields ONLY (no behavioral).

On ANY exception: falls back to majority vote of sub-agents.
"""

import logging
from typing import List, Optional

from agents.council.llm import RESPONSE_FORMAT, HeadLLM, format_reports
from agents.sub_agents.risk.credit_analyst import SubAgentReport
from env.action import LoanAction
from env.observation import LoanObservation

logger = logging.getLogger(__name__)


class HeadAgentVote:
    """
    Structured vote from a head agent.
    Imported here to avoid circular imports — used as a
    simple container class.
    """

    def __init__(
        self,
        agent_name: str,
        decision: LoanAction,
        reasoning: str,
        confidence: float,
        sub_agent_reports: List[SubAgentReport],
        source: str = "rules",
    ):
        self.agent_name = agent_name
        self.decision = decision
        self.reasoning = reasoning
        self.confidence = confidence
        self.sub_agent_reports = sub_agent_reports
        self.source = source  # "llm" or "rules"


class RiskAgent:
    """
    Chief Risk Officer head agent.
    Synthesizes reports from 3 risk sub-agents using keva1ya/qwen-risk-merged.
    Falls back to majority vote on any failure.
    """

    def __init__(self, llm: Optional[HeadLLM] = None):
        self.llm = llm

    def build_prompt(
        self, obs: LoanObservation, sub_reports: List[SubAgentReport]
    ) -> str:
        """Prompt used both at inference and by the GRPO trainer."""
        return (
            f"Assess credit risk strictly based on these sub-agent reports and financial data.\n\n"
            f"Sub-Agent Reports:\n{format_reports(sub_reports)}\n\n"
            f"Financial Data: Income {obs.income:.0f}, Credit Score {obs.credit_score}, "
            f"Employment {obs.employment_years}yr, Loan Amount {obs.loan_amount:.0f}, "
            f"Existing Debt {obs.existing_debt:.0f}, Mortgage Value {obs.mortgage_value:.0f}, "
            f"Loan Term {obs.loan_term}yr.\n\n"
            f"{RESPONSE_FORMAT}"
        )

    def evaluate(
        self,
        obs: LoanObservation,
        sub_reports: List[SubAgentReport],
        dissent_context: str,
    ) -> HeadAgentVote:
        """
        Synthesize sub-agent reports into a single risk vote using HuggingFace API.
        Falls back to majority rule.
        """
        if self.llm is None:
            return self._fallback(sub_reports)

        try:
            decision, confidence, reasoning = self.llm.ask(
                self.build_prompt(obs, sub_reports)
            )

            return HeadAgentVote(
                agent_name="RiskAgent",
                decision=decision,
                reasoning=reasoning,
                confidence=confidence,
                sub_agent_reports=sub_reports,
                source="llm",
            )

        except Exception as exc:
            logger.warning("RiskAgent LLM failed, using rules: %s", type(exc).__name__)
            return self._fallback(sub_reports)

    def _fallback(self, sub_reports: List[SubAgentReport]) -> HeadAgentVote:
        """Majority vote fallback when LLM call fails."""
        # max() keeps the first key on a tie, so a three-way split asks for more
        # information instead of approving.
        vote_map = {"REQUEST_MORE_INFO": 0, "REJECT": 0, "APPROVE": 0}
        total_conf = 0.0

        for r in sub_reports:
            rec = r.recommendation
            if rec == "REVIEW":
                rec = "REQUEST_MORE_INFO"
            if rec in vote_map:
                vote_map[rec] += 1
            total_conf += r.confidence

        majority = max(vote_map, key=vote_map.get)
        avg_conf = total_conf / max(len(sub_reports), 1)

        return HeadAgentVote(
            agent_name="RiskAgent",
            decision=LoanAction(majority),
            reasoning=f"Fallback majority vote: {vote_map}. Using rule-based aggregation.",
            confidence=avg_conf,
            sub_agent_reports=sub_reports,
        )
