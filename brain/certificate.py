"""
Certified approvals: decide which of the engine's approvals may skip human review.

The engine is new, so there is no track record for it. What a lender does have
is a book written by an older rule, and that book only shows outcomes for loans
the old rule funded (the selective labels problem). This module certifies the
new engine from such a book, before the engine lends anything on its own.

1. Rotating chair. While the book is collected, one desk is drawn at random for
   each application, with known probability, and its vote is followed. The engine can
   only choose an outcome some desk voted for, so every approval it could make
   has a known, bounded chance of having been funded. No applicant that every
   desk turned down is ever funded for the sake of data.
2. Risk score. A logistic model of default, fitted on funded loans.
3. Certificate. For a rule "approve if the engine approves and score <= t",

       E[ funded / propensity * (default - alpha) ] <= 0

   says the default rate among auto-approved loans is at most alpha. It covers
   first-look approvals; an applicant who was asked for documents sees a person. A betting
   test rejects the opposite at level delta, so the certified rule exceeds alpha
   with probability at most delta over the draw of the book.
4. Monitor. The same bet, turned around, watches live loans and raises an alarm
   when their default rate is no longer consistent with alpha.

Methods: selective labels (Lakkaraju et al. 2017), Learn then Test (Angelopoulos
et al. 2021), betting bounds (Waudby-Smith and Ramdas 2020). docs/RESEARCH.md
says what is and is not new here.
"""

import hashlib
import json
import logging
import math
import os
from dataclasses import asdict, dataclass
from typing import List, Optional

import numpy as np
import torch

from agents.voting import VoteResult
from brain.dynamic_weight_net import (
    AGENT_ORDER,
    DEFAULT_CHECKPOINT,
    WeightedDecisionResult,
    confidence_vector,
)
from brain.state_builder import PortfolioState, build_state_vector
from env.action import LoanAction
from env.observation import LoanObservation

logger = logging.getLogger(__name__)

CHAIR_FLOOR = 0.3     # share of chair draws that ignore confidence
MAX_WEIGHT = 5.0      # approvals the book could rarely have funded go to a person
COVERAGE_GRID = np.linspace(0.1, 1.0, 19)
DEFAULT_CERTIFICATE = os.path.join(os.path.dirname(DEFAULT_CHECKPOINT), "certificate.json")


# ── Rotating chair ───────────────────────────────────────────────


def vote_propensity(council: VoteResult, action: LoanAction) -> float:
    """Chance that a randomly drawn chair voted for `action`."""
    confidence = confidence_vector(council) + 1e-6
    chair = (1 - CHAIR_FLOOR) * confidence / confidence.sum() + CHAIR_FLOOR / len(AGENT_ORDER)
    return float(sum(
        p for p, agent in zip(chair, AGENT_ORDER)
        if council.vote_breakdown[agent] == action.value
    ))


def risk_features(
    obs: LoanObservation,
    council: VoteResult,
    portfolio: PortfolioState,
    result: WeightedDecisionResult,
) -> np.ndarray:
    """What the risk score sees: the state, how sure each desk is, whom the engine trusts."""
    return np.concatenate([
        build_state_vector(obs, council, portfolio),
        confidence_vector(council),
        [result.normalized_weights[a] for a in AGENT_ORDER],
    ]).astype(np.float64)


# ── Betting test ─────────────────────────────────────────────────


def log_wealth(z: np.ndarray, upper: float, stake: float = 0.75) -> np.ndarray:
    """
    Log wealth of a bettor who gains whenever z is negative, where z <= upper.

    If E[z] >= 0 the wealth is a non-negative supermartingale, so it ever reaches
    1/delta with probability at most delta (Ville's inequality). Each stake uses
    past values only.
    """
    if len(z) == 0:
        return np.zeros(1)
    k = np.arange(1, len(z) + 1)
    mean = np.concatenate([[0.0], np.cumsum(z)[:-1] / k[:-1]])
    second = np.concatenate([[1.0], np.cumsum(z * z)[:-1] / k[:-1]])
    bet = np.clip(-mean / (second + 1e-9), 0.0, stake / upper)
    return np.cumsum(np.log1p(-bet * z))


def rejects(z: np.ndarray, upper: float, delta: float) -> bool:
    return bool(log_wealth(z, upper).max() >= math.log(1 / delta))


class RiskMonitor:
    """Feed it one live outcome at a time; `alarm` latches once risk looks above alpha."""

    def __init__(self, alpha: float, delta: float = 0.1):
        self.alpha, self.delta = alpha, delta
        self.n, self.sum, self.sum_sq, self.wealth = 0, 0.0, 0.0, 0.0
        self.alarm = False

    def update(self, defaulted: bool) -> bool:
        gain = float(defaulted) - self.alpha
        bet = 0.0
        if self.n:
            bet = min(max(self.sum / self.n / (self.sum_sq / self.n + 1e-9), 0.0), 0.75 / self.alpha)
        self.wealth += math.log1p(bet * gain)
        self.n, self.sum, self.sum_sq = self.n + 1, self.sum + gain, self.sum_sq + gain * gain
        self.alarm = self.alarm or self.wealth >= math.log(1 / self.delta)
        return self.alarm


# ── Risk score ───────────────────────────────────────────────────


@dataclass
class LogisticScore:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    bias: float

    def __call__(self, features: np.ndarray) -> np.ndarray:
        return (features - self.mean) / self.scale @ self.coef + self.bias

    @classmethod
    def fit(cls, features: np.ndarray, defaulted: np.ndarray, l2: float = 1e-3) -> "LogisticScore":
        mean, scale = features.mean(0), features.std(0)
        constant = scale < 1e-9  # unseen variation must not move the score
        scale = np.where(constant, 1.0, scale)
        x = torch.tensor((features - mean) / scale)
        y = torch.tensor(defaulted.astype(np.float64))
        b = torch.zeros(x.shape[1] + 1, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([b], max_iter=60, line_search_fn="strong_wolfe")

        def loss():
            optimizer.zero_grad()
            value = torch.nn.functional.binary_cross_entropy_with_logits(x @ b[1:] + b[0], y)
            value = value + l2 * (b[1:] ** 2).sum()
            value.backward()
            return value

        optimizer.step(loss)
        b = b.detach().numpy()
        return cls(mean, scale, np.where(constant, 0.0, b[1:]), float(b[0]))


def engine_fingerprint(path: str = DEFAULT_CHECKPOINT) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ── Certificate ──────────────────────────────────────────────────


@dataclass
class Certificate:
    """`threshold` is None when nothing could be certified: everything is reviewed."""

    alpha: float
    delta: float
    threshold: Optional[float]
    score: LogisticScore
    applicants: int
    funded: int

    def covers(self, features: np.ndarray, weight: float) -> bool:
        return (
            self.threshold is not None
            and weight <= MAX_WEIGHT
            and float(self.score(features)) <= self.threshold
        )

    def save(self, path: str, metadata: dict) -> None:
        payload = asdict(self)
        payload["score"] = {
            k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in payload["score"].items()
        }
        with open(path, "w") as f:
            json.dump({**payload, "engine_sha256": engine_fingerprint(), "metadata": metadata}, f)

    @classmethod
    def load(cls, path: str = DEFAULT_CERTIFICATE) -> Optional["Certificate"]:
        """None if there is no certificate for exactly this engine."""
        if not os.path.exists(path):
            return None
        with open(path) as f:
            payload = json.load(f)
        payload.pop("metadata")
        if payload.pop("engine_sha256") != engine_fingerprint():
            logger.warning("certificate is for other engine weights; run scripts/certify.py")
            return None
        raw = payload.pop("score")
        score = LogisticScore(*(np.array(raw[k]) for k in ("mean", "scale", "coef")), raw["bias"])
        return cls(score=score, **payload)


def choose_threshold(
    scores: np.ndarray,
    z: np.ndarray,
    tune: slice,
    calibrate: slice,
    upper: float,
    delta: float,
) -> Optional[float]:
    """
    Learn then Test with an ordering learned on separate data. Candidates are
    tested from most to least promising and testing stops at the first failure,
    so no correction for multiple tests is needed.
    """
    candidates = np.quantile(scores[tune], COVERAGE_GRID)

    def promise(t: float) -> float:
        picked = z[tune][scores[tune] <= t]
        return -picked.sum() / math.sqrt((picked ** 2).sum() + 1e-9)

    best = None
    for t in sorted(candidates, key=promise, reverse=True):
        # z is 0 for unfunded applicants, who leave the wealth unchanged.
        if not rejects(z[calibrate][scores[calibrate] <= t], upper, delta):
            break
        best = t if best is None else max(best, t)
    return None if best is None else float(best)


def certify(
    features: np.ndarray,
    weights: np.ndarray,
    funded: np.ndarray,
    defaulted: np.ndarray,
    alpha: float = 0.10,
    delta: float = 0.10,
    applicants: Optional[int] = None,
    max_weight: float = MAX_WEIGHT,
) -> Certificate:
    """
    One row per applicant the new engine would approve on the first look.
    `funded` marks the ones the book funded, `weights` is 1 / propensity, and
    `defaulted` is only read where `funded` is true.
    """
    keep = weights <= max_weight + 1e-9
    features, weights, funded, defaulted = (a[keep] for a in (features, weights, funded, defaulted))
    n = len(weights)
    train, tune, calibrate = slice(0, int(0.35 * n)), slice(int(0.35 * n), int(0.55 * n)), slice(int(0.55 * n), n)

    score = LogisticScore.fit(features[train][funded[train]], defaulted[train][funded[train]])
    z = np.where(funded, weights * (np.where(funded, defaulted, 0) - alpha), 0.0)
    threshold = choose_threshold(
        score(features), z, tune, calibrate, upper=(1 - alpha) * max_weight, delta=delta
    )
    return Certificate(alpha, delta, threshold, score, applicants or n, int(funded.sum()))


def detection_delay(outcomes: List[bool], alpha: float, delta: float = 0.1) -> Optional[int]:
    """How many live loans until the monitor alarms, or None if it never does."""
    monitor = RiskMonitor(alpha, delta)
    for i, defaulted in enumerate(outcomes, start=1):
        if monitor.update(defaulted):
            return i
    return None
