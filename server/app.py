"""
HTTP and WebSocket API.

  /ws                        OpenEnv episodes (one isolated environment each)
  /reset /step /state ...    OpenEnv HTTP routes; stateless by OpenEnv's design
  POST /decide               underwrite one real application
  /health /schema /docs      open

Set APP_API_KEY to require an X-API-Key header on everything that does work.
"""

import hmac
import logging
import os
from typing import Dict, Optional

from fastapi import Request
from openenv.core.env_server.http_server import create_app
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from env.action import LoanAction
from env.observation import LoanObservation
from models import SententiaAction, SententiaObservation
from server.decision import Decision, decide_application
from server.environment import SententiaEnvironment

logger = logging.getLogger(__name__)

PROTECTED_PATHS = {"/ws", "/mcp", "/reset", "/step", "/state", "/decide"}


class ApiKeyMiddleware:
    """Plain ASGI, because FastAPI dependencies cannot cover OpenEnv's own routes."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        expected = os.getenv("APP_API_KEY", "").strip()
        if (
            expected
            and scope["type"] in ("http", "websocket")
            and scope["path"].rstrip("/") in PROTECTED_PATHS
        ):
            given = Headers(scope=scope).get("x-api-key", "")
            if not hmac.compare_digest(given.encode(), expected.encode()):
                if scope["type"] == "websocket":
                    await receive()  # websocket.connect must be read before closing
                    await send({"type": "websocket.close", "code": 1008})
                    return
                response = JSONResponse({"detail": "Invalid or missing API key"}, 401)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


app = create_app(
    SententiaEnvironment,
    SententiaAction,
    SententiaObservation,
    env_name="sententia",
    max_concurrent_envs=int(os.getenv("MAX_CONCURRENT_ENVS", "64")),
)
app.add_middleware(ApiKeyMiddleware)

# shortcut: limits are per process and in memory, move to Redis when running replicas
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

if not os.getenv("APP_API_KEY"):
    logger.warning("APP_API_KEY is not set: the API accepts anonymous requests")


class DecideRequest(BaseModel):
    applicant: LoanObservation
    multipliers: Optional[Dict[str, float]] = Field(
        default=None, description="Emphasis per head, e.g. {'FraudAgent': 2.0}"
    )
    override: Optional[LoanAction] = Field(
        default=None, description="Operator decision; cannot override a failed KYC"
    )
    documents_verified: bool = Field(
        default=False, description="True when the applicant returns after REQUEST_MORE_INFO"
    )


@app.post("/decide", response_model=Decision, tags=["Underwriting"])
@limiter.limit(os.getenv("DECIDE_RATE_LIMIT", "30/minute"))
def decide(body: DecideRequest, request: Request) -> Decision:
    """Underwrite one application with the full council and the trained engine."""
    return decide_application(
        body.applicant, None, body.multipliers, body.override, body.documents_verified
    )


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main(port=int(os.getenv("PORT", "8000")))
