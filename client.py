"""Python client for a running Sententia environment."""

from typing import Any, Dict, Optional

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from websockets.asyncio.client import connect

from models import SententiaAction, SententiaObservation, SententiaState


class SententiaEnv(EnvClient[SententiaAction, SententiaObservation, SententiaState]):
    """
    with SententiaEnv(base_url="http://localhost:8000").sync() as env:
        result = env.reset(seed=7)
        while not result.done:
            result = env.step(SententiaAction(decision="REJECT"))
    """

    def __init__(self, base_url: str, api_key: Optional[str] = None, **kwargs: Any):
        super().__init__(base_url, **kwargs)
        self._api_key = api_key

    async def connect(self) -> "SententiaEnv":
        # EnvClient has no hook for headers, and a key in the URL would end up in logs.
        if self._api_key and self._ws is None:
            self._ws = await connect(
                self._ws_url,
                additional_headers={"X-API-Key": self._api_key},
                open_timeout=self._connect_timeout,
                max_size=self._max_message_size,
            )
            return self
        return await super().connect()

    def _step_payload(self, action: SententiaAction) -> Dict[str, Any]:
        return {"decision": action.decision.value}

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[SententiaObservation]:
        reward, done = payload.get("reward"), payload.get("done", False)
        observation = SententiaObservation(
            **{**payload.get("observation", {}), "reward": reward, "done": done}
        )
        return StepResult(observation=observation, reward=reward, done=done)

    def _parse_state(self, payload: Dict[str, Any]) -> SententiaState:
        return SententiaState(**payload)
