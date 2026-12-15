"""
The decision receipt: why, who tipped it, and what would change it.

  reasons   the specialist findings behind the outcome
  pivotal   desks whose silence would have produced a different outcome
  recourse  the smallest single change that would have been approved

Pivots and recourse are found by re-running the decision, not by asking a model
to explain itself, so they describe what the system would really have done.
"""

import math
from typing import Callable, Dict, List, Optional

from pydantic import BaseModel

from agents.voting import VoteResult
from brain.dynamic_weight_net import AGENT_ORDER, DynamicWeightDecisionEngine
from brain.state_builder import PortfolioState
from env.action import LoanAction
from env.grader import is_mortgage_mode, is_strong_fraud
from env.loan_env import LoanApprovalEnv
from env.observation import LoanObservation


class Recourse(BaseModel):
    field: str
    current: float
    needed: float


class Receipt(BaseModel):
    reasons: List[str] = []
    pivotal: Dict[str, LoanAction] = {}  # desk -> outcome if that desk were silent
    recourse: List[Recourse] = []


def build_receipt(
    obs: LoanObservation,
    council: VoteResult,
    portfolio: PortfolioState,
    engine: DynamicWeightDecisionEngine,
    multipliers: Optional[Dict[str, float]],
    action: LoanAction,
    decided_by: str,
) -> Receipt:
    engine_decided = decided_by in ("learned_weights", "confidence_weights")
    receipt = Receipt(reasons=_reasons(obs, council, action, decided_by))
    if engine_decided:
        receipt.pivotal = _pivotal(obs, council, portfolio, engine, multipliers, action)

    # No advice where it would coach fraud, and none from LLM heads: every probe
    # would be another paid, non-deterministic call.
    rules_only = "llm" not in council.agent_source.values()
    if (
        action != LoanAction.APPROVE
        and (engine_decided or decided_by == "policy_veto")
        and rules_only
        and not is_strong_fraud(obs)
    ):
        receipt.recourse = _recourse(obs, portfolio, engine, multipliers)
    return receipt


def _reasons(obs, council, action, decided_by) -> List[str]:
    if decided_by == "kyc_veto":
        return ["Bank KYC verification failed."]
    reasons = []
    if decided_by == "policy_veto":
        if not 21 <= obs.age <= 60:
            reasons.append(f"Applicant age {obs.age} is outside the 21 to 60 policy range.")
        if obs.loan_term > 25:
            reasons.append(f"Loan term of {obs.loan_term} years is over the 25-year limit.")
        if obs.age + obs.loan_term > 70:
            reasons.append(f"The loan would be repaid at age {obs.age + obs.loan_term}, after 70.")
        return reasons

    # Reports come in desk order, three per desk. Use the desks that voted this way.
    for i, agent in enumerate(AGENT_ORDER):
        if council.vote_breakdown[agent] == action.value:
            for report in council.all_sub_reports[3 * i: 3 * i + 3]:
                if (report.recommendation == "APPROVE") == (action == LoanAction.APPROVE):
                    reasons.append(report.reasoning)
    return reasons


def _pivotal(obs, council, portfolio, engine, multipliers, action) -> Dict[str, LoanAction]:
    out = {}
    for agent in AGENT_ORDER:
        silenced = {**(multipliers or {}), agent: 0.0}
        other = engine.decide(obs, council, portfolio, silenced).action
        if other != action:
            out[agent] = other
    return out


def _candidates(obs: LoanObservation) -> Dict[str, list]:
    """
    Things an applicant can change, each ordered from the smallest change up.
    Whole numbers, so the value shown is exactly the value that was tested.
    """
    loan = obs.loan_amount
    return {
        "loan_amount": [round(loan * k / 20) for k in range(19, 5, -1)],
        "loan_term": sorted(
            (t for t in range(1, 26) if t != obs.loan_term), key=lambda t: abs(t - obs.loan_term)
        ),
        "existing_debt": [round(obs.existing_debt * k / 10) for k in range(9, -1, -1)] if obs.existing_debt else [],
        "mortgage_value": [
            math.ceil(loan * k / 10) for k in range(5, 14) if loan * k / 10 > obs.mortgage_value
        ],
    }


def _recourse(obs, portfolio, engine, multipliers) -> List[Recourse]:
    env = LoanApprovalEnv("hard", use_llm=False, log_dissent=False)

    def approved(candidate: LoanObservation) -> bool:
        if is_mortgage_mode(candidate):
            return True
        env.set_observation(candidate)
        council = env.get_council_recommendation()
        return engine.decide(candidate, council, portfolio, multipliers).action == LoanAction.APPROVE

    return [
        Recourse(field=field, current=getattr(obs, field), needed=value)
        for field, values in _candidates(obs).items()
        if (value := _first(values, lambda v: approved(obs.model_copy(update={field: v})))) is not None
    ]


def _first(values: list, ok: Callable) -> Optional[float]:
    return next((v for v in values if ok(v)), None)
