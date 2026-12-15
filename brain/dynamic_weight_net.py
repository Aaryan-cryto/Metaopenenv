"""
Dynamic weighting engine for final loan decisions.

The engine is a mixture of experts over the three council heads. Each head puts
its weight behind the action it voted for, and the heaviest action wins:

    pi(a | s) = sum_i  w_i(s) * 1[vote_i = a]

The weights come from a small network trained with GRPO (brain/grpo_trainer.py)
or, without a checkpoint, from each head's own confidence. Every decision is
therefore one that at least one head argued for. The exception is a veto, which
no weight can override: failed KYC or a breach of written policy is a REJECT.
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from agents.voting import VoteResult
from brain.state_builder import STATE_DIM, PortfolioState, build_state_vector
from env.action import LoanAction
from env.grader import breaches_policy
from env.observation import LoanObservation

logger = logging.getLogger(__name__)

AGENT_ORDER = ("RiskAgent", "FraudAgent", "PolicyAgent")
# Most cautious first: argmax breaks exact ties toward the front.
ACTIONS = (LoanAction.REQUEST_MORE_INFO, LoanAction.REJECT, LoanAction.APPROVE)
ACTION_INDEX = {action: i for i, action in enumerate(ACTIONS)}
DEFAULT_CHECKPOINT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "checkpoints", "weight_net.json",
)


@dataclass
class WeightedDecisionResult:
    """Final weighted decision payload."""

    action: LoanAction
    normalized_weights: Dict[str, float]
    weighted_action_scores: Dict[str, float]
    uncertainty_score: float
    weight_source: str  # "learned" or "confidence"
    veto: Optional[str] = None  # "kyc_veto" or "policy_veto"


class DynamicWeightNet(nn.Module):
    """
    Learnable weight network.
    Input: state vector + 3 confidence values.
    Output: softmax weights [risk, fraud, policy].
    """

    def __init__(self, feature_dim: int = STATE_DIM, n_agents: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim + n_agents, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_agents),
            nn.Softmax(dim=-1),
        )
        # Start from equal voice: zero logits on every state.
        nn.init.zeros_(self.net[4].weight)
        nn.init.zeros_(self.net[4].bias)

    def forward(
        self, features: torch.Tensor, confidences: torch.Tensor
    ) -> torch.Tensor:
        return self.net(torch.cat([features, confidences], dim=-1))


def save_weight_net(net: DynamicWeightNet, path: str, metadata: dict) -> None:
    """Write weights as JSON: reviewable, no pickle, and no git-lfs needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {
        k: np.round(v.numpy().astype(float), 6).tolist() for k, v in net.state_dict().items()
    }
    with open(path, "w") as f:
        json.dump({"feature_dim": STATE_DIM, "metadata": metadata, "state_dict": state}, f)


def load_weight_net(path: str) -> DynamicWeightNet:
    with open(path) as f:
        payload = json.load(f)
    if payload["feature_dim"] != STATE_DIM:
        raise ValueError(
            f"{path} was trained on {payload['feature_dim']} features, "
            f"this build uses {STATE_DIM}. Retrain with scripts/train_grpo.py."
        )
    net = DynamicWeightNet()
    net.load_state_dict({k: torch.tensor(v) for k, v in payload["state_dict"].items()})
    return net.eval()


def confidence_vector(council: VoteResult) -> np.ndarray:
    return np.array(
        [max(council.agent_confidence.get(a, 0.0), 0.0) for a in AGENT_ORDER],
        dtype=np.float32,
    )


def vote_indices(council: VoteResult) -> list:
    """Index into ACTIONS of each head's vote, in AGENT_ORDER."""
    return [ACTION_INDEX[LoanAction(council.vote_breakdown[a])] for a in AGENT_ORDER]


def veto_reason(obs: LoanObservation) -> Optional[str]:
    """
    Stops that are rules, not opinions to be outvoted: failed bank KYC and a
    breach of written lending policy. Learned weights never see these cases.
    """
    if obs.bank_kyc_status == "FAILED":
        return "kyc_veto"
    if breaches_policy(obs):
        return "policy_veto"
    return None


class DynamicWeightDecisionEngine:
    """
    Runtime decision engine using weighted head-agent votes.

    The network is trained on the rule-based heads. LLM heads vote and calibrate
    differently, so by default any LLM vote switches that decision back to
    confidence weighting; trust_llm_votes=True opts out.
    """

    def __init__(
        self,
        weight_net: Optional[DynamicWeightNet] = None,
        trust_llm_votes: bool = False,
    ):
        self.weight_net = weight_net
        self.trust_llm_votes = trust_llm_votes

    @classmethod
    def from_env(cls, path: str = DEFAULT_CHECKPOINT) -> "DynamicWeightDecisionEngine":
        """DYNAMIC_WEIGHT_USE_NEURAL: auto (default), true (LLM votes too) or false."""
        mode = os.getenv("DYNAMIC_WEIGHT_USE_NEURAL", "auto").strip().lower()
        if mode == "false":
            return cls()
        if not os.path.exists(path):
            logger.warning("no checkpoint at %s; using confidence weighting", path)
            return cls()
        return cls(load_weight_net(path), trust_llm_votes=mode == "true")

    def decide(
        self,
        obs: LoanObservation,
        council: VoteResult,
        portfolio: PortfolioState,
        manual_multipliers: Optional[Dict[str, float]] = None,
    ) -> WeightedDecisionResult:
        """
        Combine the head votes. Multipliers scale whichever weights are in use,
        so an operator can always lean on one desk.
        """
        confidences = confidence_vector(council)
        learned = self.weight_net is not None and (
            self.trust_llm_votes or "llm" not in council.agent_source.values()
        )
        if learned:
            state = build_state_vector(obs, council, portfolio)
            with torch.no_grad():
                weights = self.weight_net(
                    torch.from_numpy(state), torch.from_numpy(confidences)
                ).numpy()
        else:
            weights = confidences

        if manual_multipliers:
            weights = weights * np.array(
                [max(float(manual_multipliers.get(a, 1.0)), 0.0) for a in AGENT_ORDER],
                dtype=np.float32,
            )
        total = float(weights.sum())
        weights = weights / total if total > 1e-8 else np.full(3, 1 / 3, dtype=np.float32)

        scores = np.zeros(len(ACTIONS), dtype=np.float32)
        for weight, vote in zip(weights, vote_indices(council)):
            scores[vote] += weight

        veto = veto_reason(obs)
        action = LoanAction.REJECT if veto else ACTIONS[int(np.argmax(scores))]
        return WeightedDecisionResult(
            action=action,
            normalized_weights={a: float(w) for a, w in zip(AGENT_ORDER, weights)},
            weighted_action_scores={a.value: float(s) for a, s in zip(ACTIONS, scores)},
            uncertainty_score=float(1.0 - scores.max()),
            weight_source="learned" if learned else "confidence",
            veto=veto,
        )
