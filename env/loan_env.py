"""
Main Loan Approval Environment.

Orchestrates the three-level agent hierarchy:
  Level 1: 9 sub-agents (rule-based, no network)
  Level 2: 3 head agents (fine-tuned HF models, rule-based without a token)
  Level 3: Weighted decision engine (final decision, lives in brain/)

Task levels easy, medium and hard are one decision per episode, graded by a
rubric. The sequential, outcome-based task is env/portfolio_env.py.
"""

import logging
from typing import Optional, Tuple

from agents.council.fraud_agent import FraudAgent
from agents.council.llm import HeadLLM
from agents.council.policy_agent import PolicyAgent
from agents.council.risk_agent import RiskAgent
from agents.sub_agents.fraud.consistency_checker import ConsistencyCheckerAgent
from agents.sub_agents.fraud.identity_verifier import IdentityVerifierAgent
from agents.sub_agents.fraud.pattern_checker import PatternCheckerAgent
from agents.sub_agents.policy.compliance_officer import ComplianceOfficerAgent
from agents.sub_agents.policy.ltv_checker import LTVCheckerAgent
from agents.sub_agents.policy.term_validator import TermValidatorAgent
from agents.sub_agents.risk.credit_analyst import CreditAnalystAgent
from agents.sub_agents.risk.debt_analyzer import DebtAnalyzerAgent
from agents.sub_agents.risk.income_verifier import IncomeVerifierAgent
from agents.voting import DISSENT_LOG_PATH, VoteResult, VotingEngine, read_dissent_log
from brain.reward_shaper import calculate_shaped_reward
from brain.state_builder import PortfolioState
from env.action import LoanAction
from env.data_generator import SyntheticDataGenerator
from env.grader import (
    EasyGrader,
    HardGrader,
    MediumGrader,
    fraud_score,
    is_mortgage_mode,
    is_strong_fraud,
    risk_score,
)
from env.observation import LoanObservation

logger = logging.getLogger(__name__)


class LoanApprovalEnv:
    """
    Loan approval environment with a Gym-style reset/step contract.

    use_llm=False keeps every head on its deterministic rules, which is what
    training and tests use. log_dissent=False keeps rollouts off the disk.
    """

    def __init__(
        self,
        task_level: str = "hard",
        seed: int = 42,
        use_llm: bool = True,
        log_dissent: bool = True,
    ):
        self.task_level = task_level
        self.episode = 0
        self.generator = SyntheticDataGenerator(seed)
        self.current_obs: Optional[LoanObservation] = None
        self.portfolio = PortfolioState()
        self.log_dissent = log_dissent

        # Level 1: sub-agents by desk
        self.desks = {
            "risk": [CreditAnalystAgent(), IncomeVerifierAgent(), DebtAnalyzerAgent()],
            "fraud": [PatternCheckerAgent(), ConsistencyCheckerAgent(), IdentityVerifierAgent()],
            "policy": [ComplianceOfficerAgent(), TermValidatorAgent(), LTVCheckerAgent()],
        }

        # Level 2: council heads
        def llm(prefix: str, default_model: str) -> Optional[HeadLLM]:
            return HeadLLM.from_env(prefix, default_model) if use_llm else None

        self.heads = {
            "risk": RiskAgent(llm("RISK", "Keva1ya/qwen-risk-merged")),
            "fraud": FraudAgent(llm("FRAUD", "Keva1ya/qwen-2.5-fraud")),
            "policy": PolicyAgent(llm("POLICY", "Keva1ya/mistral-risk-model")),
        }
        # Demo mode: at least one head has no LLM behind it.
        self.demo_mode = any(head.llm is None for head in self.heads.values())

        self.voting_engine = VotingEngine(DISSENT_LOG_PATH if log_dissent else None)
        self.grader = {"easy": EasyGrader, "medium": MediumGrader}.get(
            task_level, HardGrader
        )()

    def reset(self, seed: Optional[int] = None) -> LoanObservation:
        """Start an episode with a new synthetic applicant."""
        if seed is not None:
            self.generator = SyntheticDataGenerator(seed)
        self.episode += 1
        self.current_obs = self.generator.generate().obs
        return self.current_obs

    def set_observation(self, obs: LoanObservation) -> None:
        """Start an episode with a real applicant instead of a synthetic one."""
        self.episode += 1
        self.current_obs = obs

    def get_council_recommendation(self) -> VoteResult:
        """
        Run the full Level 1 + Level 2 pipeline.
        Returns VoteResult which is a RECOMMENDATION, not final.
        """
        obs = self._require_obs()
        dissent_context = self._dissent_context()

        votes, all_sub_reports = [], []
        for desk, sub_agents in self.desks.items():
            reports = [agent.analyze(obs) for agent in sub_agents]
            all_sub_reports += reports
            votes.append(self.heads[desk].evaluate(obs, reports, dissent_context))

        vote_result = self.voting_engine.run_vote(votes, self.episode)
        vote_result.all_sub_reports = all_sub_reports
        return vote_result

    def step(self, action: LoanAction) -> Tuple[LoanObservation, float, bool, dict]:
        """
        Decide the current applicant.
        Returns (obs, reward, done, info). done is always True: the rubric
        tasks are one decision long, so call reset() for the next applicant.
        """
        obs = self._require_obs()
        info = {"mode": "normal", "episode": self.episode}

        if is_mortgage_mode(obs):
            reward = 1.0 if action == LoanAction.APPROVE else 0.0
            info.update(
                mode="mortgage_mode",
                reason=f"collateral={obs.mortgage_value:.0f} covers 1.3x loan",
            )
        elif self.task_level in ("easy", "medium"):
            graded = self.grader.grade(obs, action)
            reward = graded.score
            info["reason"] = graded.reason
        else:
            financial_risk = self._get_financial_risk(obs)
            behavioral_risk = self._get_behavioral_risk(obs)
            graded = self.grader.grade(obs, action, financial_risk, behavioral_risk)
            reward = calculate_shaped_reward(obs, action.value, self.task_level)
            info.update(
                reason=graded.reason,
                grader_score=graded.score,
                financial_risk=financial_risk,
                behavioral_risk=behavioral_risk,
            )

        self.portfolio.update(action.value, reward)
        logger.info(
            "episode=%d task=%s mode=%s action=%s reward=%.3f",
            self.episode, self.task_level, info["mode"], action.value, reward,
        )
        self.current_obs = None
        return obs, reward, True, info

    def state(self) -> Optional[LoanObservation]:
        """Return the applicant awaiting a decision, if any."""
        return self.current_obs

    def _require_obs(self) -> LoanObservation:
        if self.current_obs is None:
            raise RuntimeError("No applicant to decide. Call reset() first.")
        return self.current_obs

    def _get_financial_risk(self, obs: LoanObservation) -> str:
        """Classify financial risk level."""
        rs = risk_score(obs)
        if rs > 0.65:
            return "LOW"
        return "MODERATE" if rs > 0.4 else "HIGH"

    def _get_behavioral_risk(self, obs: LoanObservation) -> str:
        """Classify behavioral risk level."""
        if is_strong_fraud(obs):
            return "HIGH"
        if fraud_score(obs) == 1 or obs.application_consistency < 0.6:
            return "MODERATE"
        return "LOW"

    def _dissent_context(self) -> str:
        """Last 5 dissents as text for the head agents."""
        entries = read_dissent_log(limit=5) if self.log_dissent else []
        return "\n".join(
            f"Episode {e['episode']}: {e['dissenting_agent']} voted "
            f"{e['minority_decision']} against {e['majority_decision']}. "
            f"Reason: {e['dissent_reason']}"
            for e in entries
        ) or "No dissent history yet."
