"""OpenEnv adapter over LoanApprovalEnv and PortfolioLendingEnv."""

import secrets
from typing import Any, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import EnvironmentMetadata

from env.loan_env import LoanApprovalEnv
from env.portfolio_env import PortfolioLendingEnv
from models import SententiaAction, SententiaObservation, SententiaState, TaskName


class SententiaEnvironment(Environment):
    """
    One instance per WebSocket session. Council heads run on their rules, so an
    episode is a deterministic function of the seed and the agent's actions.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        super().__init__()
        self._env: Optional[LoanApprovalEnv] = None
        self._state = SententiaState(episode_id=str(uuid4()))

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task: TaskName = "portfolio",
        **kwargs: Any,
    ) -> SententiaObservation:
        self._state = SententiaState(episode_id=episode_id or str(uuid4()), task=task)
        seed = secrets.randbits(31) if seed is None else seed
        if task == "portfolio":
            self._env = PortfolioLendingEnv(seed=seed)
        else:
            self._env = LoanApprovalEnv(task, seed=seed, use_llm=False, log_dissent=False)
        self._env.reset()
        return self._observe(message="new episode")

    def step(
        self, action: SententiaAction, timeout_s: Optional[float] = None, **kwargs: Any
    ) -> SententiaObservation:
        if self._env is None or self._env.current_obs is None:
            return SententiaObservation(
                done=True, reward=0.0,
                message="No open episode. Call reset first, over one /ws session: "
                        "plain HTTP /reset and /step do not share state.",
            )
        _, reward, done, info = self._env.step(action.decision)
        self._state.step_count += 1
        self._state.position = getattr(self._env, "position", 1)
        self._state.total_reward += reward
        return self._observe(reward=reward, done=done, message=info["reason"])

    @property
    def state(self) -> SententiaState:
        return self._state

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="sententia",
            description="Underwrite a queue of loan applicants with finite capital.",
            version="2.0.0",
        )

    def _observe(self, message: str, reward: float = 0.0, done: bool = False) -> SententiaObservation:
        votes = {} if done else self._env.get_council_recommendation().vote_breakdown
        return SententiaObservation(
            applicant=self._env.current_obs,
            council_votes=votes,
            documents_verified=self._env.portfolio.info_requested,
            free_capital=self._env.portfolio.current_capital,
            message=message,
            reward=reward,
            done=done,
        )
