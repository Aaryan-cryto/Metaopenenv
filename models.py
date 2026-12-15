"""Wire types of the OpenEnv environment."""

from typing import Dict, Literal, Optional

from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field

from env.action import LoanAction
from env.observation import LoanObservation

TaskName = Literal["portfolio", "easy", "medium", "hard"]


class SententiaAction(Action):
    decision: LoanAction = Field(description="What to do with the current applicant")


class SententiaObservation(Observation):
    """The applicant to decide, the council's advice and the state of the book."""

    applicant: Optional[LoanObservation] = Field(
        default=None, description="Application awaiting a decision; null once done"
    )
    council_votes: Dict[str, str] = Field(
        default_factory=dict, description="Advisory vote of each council head"
    )
    documents_verified: bool = Field(
        default=False, description="REQUEST_MORE_INFO was already used on this applicant"
    )
    free_capital: float = Field(default=0.0, description="Capital available to lend")
    message: str = Field(default="", description="Result of the previous decision")


class SententiaState(State):
    task: TaskName = "portfolio"
    position: int = 0
    total_reward: float = 0.0
