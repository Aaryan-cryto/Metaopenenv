"""
Portfolio lending: the sequential task the weight network is trained on.

One episode is a queue of applicants and a finite pot of capital.
  APPROVE            locks the loan amount for MATURITY applicants, then returns
                     it plus or minus the realised profit. A loan larger than
                     the free capital is declined.
  REJECT             costs nothing and earns nothing.
  REQUEST_MORE_INFO  costs INFO_COST once, resolves pending KYC and removes the
                     measurement noise, and the same applicant must be decided
                     again. Asking twice loses the applicant.

Reward is realised profit or loss divided by REWARD_SCALE, not a rubric score.
The agent never sees the latent truth, only the outcome of loans it funded.
"""

from typing import Optional, Tuple

from brain.state_builder import PortfolioState
from env.action import LoanAction
from env.data_generator import Applicant, SyntheticDataGenerator
from env.loan_env import LoanApprovalEnv
from env.observation import LoanObservation

QUEUE_LENGTH = 24
START_CAPITAL = 1_000_000.0
RUIN_FRACTION = 0.4     # the episode ends if total equity falls below this
MATURITY = 8
INFO_COST = 2_500.0
REWARD_SCALE = 500_000.0


class PortfolioLendingEnv(LoanApprovalEnv):
    """Fund a queue of applicants without running out of money."""

    def __init__(self, seed: int = 42, use_llm: bool = False, log_dissent: bool = False):
        super().__init__("portfolio", seed, use_llm, log_dissent)

    def reset(self, seed: Optional[int] = None) -> LoanObservation:
        if seed is not None:
            self.generator = SyntheticDataGenerator(seed)
        self.episode += 1
        self.portfolio = PortfolioState()
        self.equity = START_CAPITAL
        self.position = 0
        self._locked: list = []  # (maturity position, amount)
        self._next_applicant()
        return self.current_obs

    def set_observation(self, obs: LoanObservation) -> None:
        raise NotImplementedError("portfolio outcomes need a synthetic applicant")

    def step(self, action: LoanAction) -> Tuple[LoanObservation, float, bool, dict]:
        self._require_obs()
        applicant: Applicant = self._applicant
        portfolio = self.portfolio
        info = {"mode": "portfolio", "episode": self.episode, "position": self.position}

        pnl = 0.0
        advance = True
        if action == LoanAction.APPROVE:
            if applicant.obs.loan_amount > portfolio.current_capital:
                info["reason"] = "declined: not enough free capital"
                action = LoanAction.REJECT
            else:
                pnl = applicant.pnl_if_approved
                self._locked.append((self.position + MATURITY, applicant.obs.loan_amount))
                portfolio.total_defaults += applicant.will_default
                info.update(
                    reason="loan defaulted" if applicant.will_default else "loan repaid",
                    defaulted=applicant.will_default,
                )
        elif action == LoanAction.REQUEST_MORE_INFO:
            pnl = -INFO_COST
            if portfolio.info_requested:
                info["reason"] = "applicant withdrew after a second request"
            else:
                info["reason"] = "documents verified"
                advance = False
        info.setdefault("reason", "declined")

        self.equity += pnl
        reward = pnl / REWARD_SCALE
        portfolio.update(action.value, reward)

        if advance:
            self.position += 1
            ruined = self.equity < RUIN_FRACTION * START_CAPITAL
            done = ruined or self.position >= QUEUE_LENGTH
            if not done:
                self._next_applicant()
        else:
            done = False
            portfolio.info_requested = True
            self.current_obs = applicant.verified

        self._refresh_capital()
        info.update(equity=self.equity, free_capital=portfolio.current_capital)
        obs = self.current_obs
        if done:
            info["profit"] = self.equity - START_CAPITAL
            self.current_obs = None
        return obs, reward, done, info

    def _next_applicant(self) -> None:
        self._applicant = self.generator.generate()
        self.current_obs = self._applicant.obs
        self.portfolio.info_requested = False
        self.portfolio.progress = self.position / QUEUE_LENGTH
        self._refresh_capital()

    def _refresh_capital(self) -> None:
        self._locked = [(t, amt) for t, amt in self._locked if t > self.position]
        self.portfolio.current_capital = max(
            self.equity - sum(amt for _, amt in self._locked), 0.0
        )
