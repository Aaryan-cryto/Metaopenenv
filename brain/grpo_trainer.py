"""
GRPO for the council weight network.

Group Relative Policy Optimization replaces a learned critic with a group
baseline: several rollouts start from the same seed, so they face the same
applicants, and each decision is scored against the average of its siblings at
the same applicant. Per iteration:

  1. roll out `group_size` copies of each seed, sampling actions from
     pi(a|s) = sum of the weights of the heads that voted for a
  2. advantage = discounted return-to-go minus the group mean
  3. several epochs of the PPO clipped surrogate, plus beta * KL(w || uniform),
     which anchors the policy to a council where every desk has equal voice

Advantages are scaled by one standard deviation per batch, not per group: when
siblings agree, per-group scaling would blow pure outcome noise up to unit size.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np
import torch

from agents.voting import VoteResult
from brain.dynamic_weight_net import (
    ACTIONS,
    DynamicWeightNet,
    confidence_vector,
    veto_reason,
    vote_indices,
)
from brain.state_builder import build_state_vector
from env.action import LoanAction
from env.observation import LoanObservation
from env.portfolio_env import PortfolioLendingEnv


@dataclass
class GRPOConfig:
    iterations: int = 150
    seeds_per_iteration: int = 16
    group_size: int = 8
    gamma: float = 0.9      # per applicant, not per request
    lr: float = 3e-3
    clip: float = 0.2
    beta: float = 0.01      # weight of KL(w || uniform)
    epochs: int = 4
    seed: int = 0

    def __post_init__(self):
        if self.group_size < 2:
            raise ValueError("GRPO needs at least 2 rollouts per group")


class CouncilCache:
    """Rule-based heads are pure functions of the applicant; siblings share them."""

    def __init__(self):
        self._votes: Dict[LoanObservation, VoteResult] = {}

    def __call__(self, env: PortfolioLendingEnv) -> VoteResult:
        obs = env.current_obs
        if obs not in self._votes:
            self._votes[obs] = env.get_council_recommendation()
        return self._votes[obs]


def action_probs(weights: torch.Tensor, votes: torch.Tensor) -> torch.Tensor:
    """(N, 3) head weights and (N, 3) vote indices to (N, 3) action probabilities."""
    return torch.zeros(len(weights), len(ACTIONS)).scatter_add(1, votes, weights)


def returns_to_go(rewards: Sequence[float], positions: Sequence[int], gamma: float) -> List[float]:
    """Discount by applicants passed, so asking for documents is not a delay."""
    out = [0.0] * len(rewards)
    future, next_pos = 0.0, None
    for t in reversed(range(len(rewards))):
        hop = 0 if next_pos is None else next_pos - positions[t]
        future = rewards[t] + gamma**hop * future
        next_pos = positions[t]
        out[t] = future
    return out


class GRPOTrainer:
    def __init__(self, config: GRPOConfig):
        self.config = config
        torch.manual_seed(config.seed)
        self.net = DynamicWeightNet()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=config.lr)
        self.generator = torch.Generator().manual_seed(config.seed)
        # Training seeds start at 1_000_000; evaluation uses small seeds.
        self.next_seed = 1_000_000 * (config.seed + 1)

    def collect(self) -> Dict[str, torch.Tensor]:
        """Roll out one batch of groups and attach group-relative advantages."""
        cfg = self.config
        seeds = range(self.next_seed, self.next_seed + cfg.seeds_per_iteration)
        self.next_seed += cfg.seeds_per_iteration

        council_for = CouncilCache()
        runs = [(s, PortfolioLendingEnv(seed=s)) for s in seeds for _ in range(cfg.group_size)]
        for _, env in runs:
            env.reset()
        steps = [[] for _ in runs]
        profits = [0.0] * len(runs)
        active = list(range(len(runs)))

        while active:
            states, confs, votes = [], [], []
            for i in active:
                env = runs[i][1]
                council = council_for(env)
                states.append(build_state_vector(env.current_obs, council, env.portfolio))
                confs.append(confidence_vector(council))
                votes.append(vote_indices(council))
            s = torch.from_numpy(np.stack(states))
            c = torch.from_numpy(np.stack(confs))
            v = torch.tensor(votes)
            with torch.no_grad():
                probs = action_probs(self.net(s, c), v)
            picks = torch.multinomial(probs, 1, generator=self.generator).squeeze(1)

            still_active = []
            for row, i in enumerate(active):
                env = runs[i][1]
                vetoed = veto_reason(env.current_obs) is not None
                pick = int(picks[row])
                key = (runs[i][0], env.position, env.portfolio.info_requested)
                action = LoanAction.REJECT if vetoed else ACTIONS[pick]
                _, reward, done, info = env.step(action)
                steps[i].append(
                    dict(state=s[row], conf=c[row], votes=v[row], action=pick, key=key,
                         old_logp=float(torch.log(probs[row, pick])), reward=reward,
                         # No choice was made if vetoed or if the council is unanimous.
                         learnable=not vetoed and len(set(votes[row])) > 1)
                )
                if done:
                    profits[i] = info["profit"]
                else:
                    still_active.append(i)
            active = still_active

        groups = defaultdict(list)
        for traj in steps:
            rtg = returns_to_go([d["reward"] for d in traj], [d["key"][1] for d in traj], cfg.gamma)
            for d, g in zip(traj, rtg):
                d["return"] = g
                groups[d["key"]].append(g)
        batch = [d for traj in steps for d in traj if d["learnable"]]
        adv = torch.tensor([d["return"] - float(np.mean(groups[d["key"]])) for d in batch])
        return dict(
            state=torch.stack([d["state"] for d in batch]),
            conf=torch.stack([d["conf"] for d in batch]),
            votes=torch.stack([d["votes"] for d in batch]),
            action=torch.tensor([d["action"] for d in batch]),
            old_logp=torch.tensor([d["old_logp"] for d in batch]),
            advantage=(adv / (adv.std() + 1e-8)).float(),
            profit=torch.tensor(profits),
        )

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        cfg = self.config
        for _ in range(cfg.epochs):
            weights = self.net(batch["state"], batch["conf"])
            probs = action_probs(weights, batch["votes"])
            logp = torch.log(probs.gather(1, batch["action"][:, None]).squeeze(1) + 1e-8)
            ratio = torch.exp(logp - batch["old_logp"])
            clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
            adv = batch["advantage"]
            surrogate = torch.min(ratio * adv, clipped * adv).mean()
            kl = (weights * torch.log(weights * weights.shape[1] + 1e-8)).sum(1).mean()
            loss = -surrogate + cfg.beta * kl
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()
        return {"loss": loss.item(), "kl_to_uniform": kl.item()}

    def train(self, on_iteration: Callable[[int, dict], None] = lambda i, m: None) -> DynamicWeightNet:
        for i in range(self.config.iterations):
            batch = self.collect()
            metrics = self.update(batch)
            metrics["train_profit"] = float(batch["profit"].mean())
            on_iteration(i + 1, metrics)
        return self.net
