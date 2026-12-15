"""Decide one real application: the code path behind both /decide and the UI."""

import os
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel

from agents.sub_agents.risk.credit_analyst import SubAgentReport
from agents.voting import DissentLog
from brain.certificate import Certificate, risk_features, vote_propensity
from brain.dynamic_weight_net import DynamicWeightDecisionEngine
from brain.state_builder import PortfolioState, build_state_vector
from brain.trace_buffer import TraceLog, TraceRecord
from env.action import LoanAction
from env.grader import is_mortgage_mode
from env.loan_env import LoanApprovalEnv
from env.observation import LoanObservation
from server.receipt import Receipt, build_receipt

engine = DynamicWeightDecisionEngine.from_env()
certificate = Certificate.load()
trace_log = TraceLog(
    path=os.getenv("RL_TRACE_PATH", "logs/rl_trace.jsonl"),
    enabled=os.getenv("RL_TRACE_ENABLED", "true").lower() == "true",
)


class HeadVote(BaseModel):
    vote: LoanAction
    confidence: float
    weight: float
    source: str
    reasoning: str


class Decision(BaseModel):
    decision_id: str
    action: LoanAction
    # mortgage_mode, kyc_veto, policy_veto, operator, learned_weights or confidence_weights
    decided_by: str
    council_recommendation: Optional[LoanAction] = None
    uncertainty: float = 0.0
    heads: Dict[str, HeadVote] = {}
    sub_reports: List[SubAgentReport] = []
    dissent: Optional[DissentLog] = None
    reward: float
    reason: str
    receipt: Receipt = Receipt()
    needs_review: bool = False  # an approval a person should confirm first
    review_note: str = ""


def review_approval(obs, council, multipliers, documents_verified) -> Tuple[bool, str]:
    """
    May this approval skip a person? Only inside the population the certificate
    was issued for: first looks, rule-based votes, the engine on neutral settings
    with an empty portfolio.
    """
    if certificate is None:
        return True, "No valid certificate for these engine weights."
    if documents_verified:
        return True, "Second look: approvals after a document request go to a person."
    if "llm" in council.agent_source.values():
        return True, "An LLM voted; the certificate covers rule-based votes only."
    if multipliers and len(set(multipliers.values())) > 1:
        return True, "Desk emphasis was changed by hand."
    fresh = PortfolioState()
    result = engine.decide(obs, council, fresh)
    weight = 1 / max(vote_propensity(council, LoanAction.APPROVE), 1e-9)
    if result.action != LoanAction.APPROVE or not certificate.covers(
        risk_features(obs, council, fresh, result), weight
    ):
        return True, "Risk score is above the certified limit."
    return False, (
        f"Certified: default rate among these approvals is at most {certificate.alpha:.0%}, "
        f"with {1 - certificate.delta:.0%} confidence, on the simulated book."
    )


def decide_application(
    obs: LoanObservation,
    portfolio: Optional[PortfolioState] = None,
    multipliers: Optional[Dict[str, float]] = None,
    override: Optional[LoanAction] = None,
    documents_verified: bool = False,
) -> Decision:
    """
    Run the three-level pipeline. An operator override beats everything except
    failed KYC: a person may grant a policy exception, and the trace records it.
    """
    # A fresh env per call: requests must not share the applicant slot.
    env = LoanApprovalEnv("hard")
    if portfolio is not None:
        env.portfolio = portfolio
        env.episode = portfolio.total_decisions
    env.portfolio.info_requested = documents_verified
    env.set_observation(obs)
    decision_id = str(uuid4())

    if override is None and is_mortgage_mode(obs):
        _, reward, _, info = env.step(LoanAction.APPROVE)
        trace_log.append(TraceRecord(
            decision_id=decision_id, state=[], final_action=LoanAction.APPROVE.value,
            decided_by="mortgage_mode", reward=reward, head_votes={}, head_confidences={},
            head_sources={}, weights={}, action_scores={},
        ))
        return Decision(
            decision_id=decision_id, action=LoanAction.APPROVE,
            decided_by="mortgage_mode", reward=reward, reason=info["reason"],
            receipt=Receipt(reasons=["Collateral covers at least 1.3 times the loan."]),
        )

    council = env.get_council_recommendation()
    result = engine.decide(obs, council, env.portfolio, multipliers)
    state = build_state_vector(obs, council, env.portfolio)

    action, decided_by = result.action, f"{result.weight_source}_weights"
    if result.veto:
        decided_by = result.veto
    if override is not None and result.veto != "kyc_veto":
        action, decided_by = override, "operator"

    needs_review, review_note = False, ""
    if action == LoanAction.APPROVE and decided_by != "operator":
        needs_review, review_note = review_approval(obs, council, multipliers, documents_verified)

    # Before step(): deciding the applicant moves the portfolio state.
    receipt = build_receipt(
        obs, council, env.portfolio, engine, multipliers, action, decided_by
    )
    _, reward, _, info = env.step(action)
    trace_log.append(TraceRecord(
        decision_id=decision_id,
        state=[round(float(x), 5) for x in state],
        final_action=action.value,
        decided_by=decided_by,
        reward=reward,
        head_votes=council.vote_breakdown,
        head_confidences=council.agent_confidence,
        head_sources=council.agent_source,
        weights=result.normalized_weights,
        action_scores=result.weighted_action_scores,
    ))
    return Decision(
        decision_id=decision_id,
        action=action,
        decided_by=decided_by,
        council_recommendation=council.council_recommendation,
        uncertainty=result.uncertainty_score,
        heads={
            name: HeadVote(
                vote=vote,
                confidence=council.agent_confidence[name],
                weight=result.normalized_weights[name],
                source=council.agent_source[name],
                reasoning=council.agent_reasoning[name],
            )
            for name, vote in council.vote_breakdown.items()
        },
        sub_reports=council.all_sub_reports,
        dissent=council.dissent_log,
        reward=reward,
        reason=info["reason"],
        receipt=receipt,
        needs_review=needs_review,
        review_note=review_note,
    )
