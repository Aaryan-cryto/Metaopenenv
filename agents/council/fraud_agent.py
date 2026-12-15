"""
Fraud Agent - Head Agent (Level 2).

Chief Fraud Officer. Default model: Keva1ya/qwen-2.5-fraud.
Consumes: PatternChecker + ConsistencyChecker + KYCVerifier reports.
Prompt receives behavioral fields plus limited context features.

Explicit safeguards:
- Bank KYC failed => hard REJECT veto
- Bank KYC pending + additional fraud signals => likely identity/fraud
  escalation and hard REJECT
- Bank KYC pending alone => REQUEST_MORE_INFO / human verification
"""

import logging
from typing import List, Optional

from agents.council.llm import RESPONSE_FORMAT, HeadLLM, format_reports
from agents.council.risk_agent import HeadAgentVote
from agents.sub_agents.risk.credit_analyst import SubAgentReport
from env.action import LoanAction
from env.observation import LoanObservation

logger = logging.getLogger(__name__)


class FraudAgent:
    """
    Chief Fraud Officer head agent.
    Synthesizes reports from fraud sub-agents using HuggingFace API, with
    explicit post-check guards for identity-fraud veto behavior.
    """

    def __init__(self, llm: Optional[HeadLLM] = None):
        self.llm = llm

    def build_prompt(
        self, obs: LoanObservation, sub_reports: List[SubAgentReport]
    ) -> str:
        """Prompt used both at inference and by the GRPO trainer."""
        return (
            f"Evaluate only behavioral and fraud signals. Never evaluate financial capacity as credit risk.\n"
            f"KYCVerifier reports the bank-owned KYC status.\n\n"
            f"Sub-Agent Reports:\n{format_reports(sub_reports)}\n\n"
            f"Applicant Behavioral Data:\n"
            f"Spending Volatility: {obs.spending_volatility:.2f}\n"
            f"Loan Purpose Clarity: {obs.loan_purpose_clarity:.2f}\n"
            f"Application Consistency: {obs.application_consistency:.2f}\n"
            f"Previous Defaults: {obs.previous_defaults}\n"
            f"Income (context only): {obs.income:.0f}\n"
            f"Employment (context only): {obs.employment_years}yr\n\n"
            f"Identity Guidance:\n"
            f"Bank KYC status: {self._extract_identity_status(sub_reports)}\n"
            f"Pattern fraud score: {self._extract_pattern_fraud_score(sub_reports)}\n"
            f"Consistency flag count: {self._consistency_flag_count(sub_reports)}\n\n"
            f"{RESPONSE_FORMAT}"
        )

    def evaluate(
        self,
        obs: LoanObservation,
        sub_reports: List[SubAgentReport],
        dissent_context: str,
    ) -> HeadAgentVote:
        """
        Synthesize fraud sub-agent reports into a single vote.
        Uses the configured HF API with deterministic guardrails and fallback.
        """
        identity_status = self._extract_identity_status(sub_reports)
        fraud_score = self._extract_pattern_fraud_score(sub_reports)
        consistency = obs.application_consistency
        consistency_flags = self._consistency_flag_count(sub_reports)

        if self.llm is None:
            return self._fallback(
                obs=obs,
                sub_reports=sub_reports,
                identity_status=identity_status,
                fraud_score=fraud_score,
                consistency_flags=consistency_flags,
            )

        try:
            decision, confidence, reasoning = self.llm.ask(
                self.build_prompt(obs, sub_reports)
            )

            # Deterministic guards take precedence over LLM decisions
            decision, confidence, reasoning = self._apply_identity_guards(
                decision=decision,
                confidence=confidence,
                reasoning=reasoning,
                identity_status=identity_status,
                fraud_score=fraud_score,
                consistency=consistency,
                consistency_flags=consistency_flags,
            )

            return HeadAgentVote(
                agent_name="FraudAgent",
                decision=decision,
                reasoning=reasoning,
                confidence=confidence,
                sub_agent_reports=sub_reports,
                source="llm",
            )

        except Exception as exc:
            logger.warning("FraudAgent LLM failed, using rules: %s", type(exc).__name__)
            return self._fallback(
                obs=obs,
                sub_reports=sub_reports,
                identity_status=identity_status,
                fraud_score=fraud_score,
                consistency_flags=consistency_flags,
            )

    def _extract_pattern_fraud_score(self, sub_reports: List[SubAgentReport]) -> int:
        fraud_score = 0
        for report in sub_reports:
            if report.agent_name != "PatternChecker":
                continue
            for flag in report.key_flags:
                if "fraud_score:" not in flag:
                    continue
                try:
                    fraud_score = int(flag.split(":")[1].split("/")[0].strip())
                except (ValueError, IndexError):
                    fraud_score = 0
        return fraud_score

    def _extract_identity_status(self, sub_reports: List[SubAgentReport]) -> str:
        for report in sub_reports:
            if report.agent_name != "KYCVerifier":
                continue
            if report.recommendation == "REJECT":
                return "FAILED"
            if report.recommendation == "REVIEW":
                return "PENDING"
            return "VERIFIED"
        return "UNKNOWN"

    def _consistency_flag_count(self, sub_reports: List[SubAgentReport]) -> int:
        for report in sub_reports:
            if report.agent_name == "ConsistencyChecker":
                return len(report.key_flags)
        return 0

    def _apply_identity_guards(
        self,
        decision: LoanAction,
        confidence: float,
        reasoning: str,
        identity_status: str,
        fraud_score: int,
        consistency: float,
        consistency_flags: int,
    ):
        extra_fraud_signal = (
            fraud_score >= 1 or consistency < 0.5 or consistency_flags >= 1
        )

        if identity_status == "FAILED":
            return (
                LoanAction.REJECT,
                max(confidence, 0.95),
                "KYCVerifier triggered a hard fraud veto because bank KYC failed.",
            )

        if identity_status == "PENDING" and extra_fraud_signal:
            return (
                LoanAction.REJECT,
                max(confidence, 0.9),
                "Pending bank KYC combined with additional fraud signals was "
                "treated as a likely fraud escalation, triggering a hard veto.",
            )

        if identity_status == "PENDING":
            return (
                LoanAction.REQUEST_MORE_INFO,
                max(confidence, 0.75),
                "Pending bank KYC requires human verification "
                "before clearing the application on fraud grounds.",
            )

        return decision, confidence, reasoning

    def _fallback(
        self,
        obs: LoanObservation,
        sub_reports: List[SubAgentReport],
        identity_status: str,
        fraud_score: int,
        consistency_flags: int,
    ) -> HeadAgentVote:
        """Deterministic fallback with identity-veto safeguards."""
        consistency = obs.application_consistency
        decision, confidence, reasoning = self._apply_identity_guards(
            decision=LoanAction.APPROVE,
            confidence=0.8,
            reasoning="Fallback: defaulting to no major fraud concern.",
            identity_status=identity_status,
            fraud_score=fraud_score,
            consistency=consistency,
            consistency_flags=consistency_flags,
        )

        if decision != LoanAction.APPROVE:
            return HeadAgentVote(
                agent_name="FraudAgent",
                decision=decision,
                reasoning=reasoning,
                confidence=confidence,
                sub_agent_reports=sub_reports,
            )

        if fraud_score >= 2 or consistency < 0.3:
            decision = LoanAction.REJECT
            confidence = 0.9
            reasoning = (
                f"Fallback: Strong fraud signal. "
                f"fraud_score={fraud_score}, consistency={consistency:.2f}."
            )
        elif fraud_score == 1 or consistency_flags >= 1:
            decision = LoanAction.REQUEST_MORE_INFO
            confidence = 0.65
            reasoning = (
                "Fallback: Moderate fraud signal or inconsistency concern. "
                f"fraud_score={fraud_score}, consistency_flags={consistency_flags}."
            )
        else:
            decision = LoanAction.APPROVE
            confidence = 0.8
            reasoning = (
                f"Fallback: No significant fraud signals. "
                f"fraud_score={fraud_score}, consistency={consistency:.2f}."
            )

        return HeadAgentVote(
            agent_name="FraudAgent",
            decision=decision,
            reasoning=reasoning,
            confidence=confidence,
            sub_agent_reports=sub_reports,
        )
