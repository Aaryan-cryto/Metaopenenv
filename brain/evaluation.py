"""Run decision policies on held-out portfolio episodes."""

from typing import Callable, Dict, List, Sequence

import numpy as np

from agents.voting import VoteResult
from brain.dynamic_weight_net import (
    ACTIONS,
    AGENT_ORDER,
    DynamicWeightDecisionEngine,
    veto_reason,
)
from brain.grpo_trainer import CouncilCache
from brain.reward_shaper import calculate_shaped_reward
from env.action import LoanAction
from env.portfolio_env import PortfolioLendingEnv

Policy = Callable[[PortfolioLendingEnv, VoteResult], LoanAction]

TEST_SEEDS = range(10_000, 10_500)
VALIDATION_SEEDS = range(20_000, 20_200)


def engine_policy(engine: DynamicWeightDecisionEngine, multipliers=None) -> Policy:
    return lambda env, council: engine.decide(
        env.current_obs, council, env.portfolio, multipliers
    ).action


def static_weight_policy(weights: Sequence[float]) -> Policy:
    """Fixed desk weights, ignoring confidence and state."""

    def policy(env, council):
        scores = {a: 0.0 for a in ACTIONS}
        for w, agent in zip(weights, AGENT_ORDER):
            scores[LoanAction(council.vote_breakdown[agent])] += w
        return max(ACTIONS, key=scores.get)

    return policy


def baselines() -> Dict[str, Policy]:
    return {
        "approve_all": lambda env, council: LoanAction.APPROVE,
        "reject_all": lambda env, council: LoanAction.REJECT,
        "reward_rubric": lambda env, council: max(
            ACTIONS, key=lambda a: calculate_shaped_reward(env.current_obs, a.value, "hard")
        ),
        "council_majority": lambda env, council: council.council_recommendation,
        "confidence_weighted": engine_policy(DynamicWeightDecisionEngine()),
        "risk_desk_only": static_weight_policy((1, 0, 0)),
        "fraud_desk_only": static_weight_policy((0, 1, 0)),
        "policy_desk_only": static_weight_policy((0, 0, 1)),
    }


def run_episodes(policy: Policy, seeds: Sequence[int]) -> List[dict]:
    """One result per seed. The KYC and policy vetoes apply to every policy alike."""
    council_for = CouncilCache()
    results = []
    for seed in seeds:
        env = PortfolioLendingEnv(seed=seed)
        env.reset()
        counts = dict(approved=0, defaulted=0, fraud_funded=0, info_requests=0)
        done = False
        while not done:
            action = policy(env, council_for(env))
            if veto_reason(env.current_obs):
                action = LoanAction.REJECT
            is_fraud = env._applicant.is_fraud  # scoring only, never shown to the policy
            _, _, done, info = env.step(action)
            if "defaulted" in info:
                counts["approved"] += 1
                counts["defaulted"] += info["defaulted"]
                counts["fraud_funded"] += is_fraud
            counts["info_requests"] += action == LoanAction.REQUEST_MORE_INFO
        results.append(dict(seed=seed, profit=info["profit"], **counts))
    return results


def summarize(results: List[dict]) -> dict:
    """Mean profit with a 95% normal confidence interval, and portfolio quality."""
    profit = np.array([r["profit"] for r in results])
    approved = sum(r["approved"] for r in results)
    return {
        "episodes": len(results),
        "mean_profit": float(profit.mean()),
        "ci95": float(1.96 * profit.std(ddof=1) / np.sqrt(len(profit))),
        "loss_making_episodes": float((profit < 0).mean()),
        "approvals_per_episode": approved / len(results),
        "default_rate": sum(r["defaulted"] for r in results) / max(approved, 1),
        "fraud_share_of_book": sum(r["fraud_funded"] for r in results) / max(approved, 1),
        "info_requests_per_episode": sum(r["info_requests"] for r in results) / len(results),
    }
