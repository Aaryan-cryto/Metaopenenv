"""
Shared LLM plumbing for the three council heads.

A head is live when it has a token; otherwise it uses its rule-based fallback.
Per-head configuration, e.g. for RiskAgent:
  RISK_MODEL     Hub model id or the name an OpenAI-compatible server expects
  RISK_API_BASE  dedicated endpoint URL (HF Inference Endpoint, vLLM, TGI)
  RISK_API_KEY   overrides HF_TOKEN
"""

import os
import re
from typing import List, Optional, Tuple

from huggingface_hub import InferenceClient

from agents.sub_agents.risk.credit_analyst import SubAgentReport
from env.action import LoanAction

RESPONSE_FORMAT = (
    "Respond ONLY with:\n"
    "DECISION: <APPROVE|REJECT|REQUEST_MORE_INFO>\n"
    "CONFIDENCE: <0.0-1.0>\n"
    "REASONING: <2 sentences>"
)


def env_secret(name: str) -> str:
    """Load an env var and strip surrounding whitespace and quotes."""
    return os.getenv(name, "").strip().strip("'\"").strip()


class HeadLLM:
    """Chat client for one council head."""

    def __init__(self, client: InferenceClient, model: str):
        self.client = client
        self.model = model

    @classmethod
    def from_env(cls, prefix: str, default_model: str) -> Optional["HeadLLM"]:
        token = env_secret(f"{prefix}_API_KEY") or env_secret("HF_TOKEN")
        if not token:
            return None
        model = env_secret(f"{prefix}_MODEL") or default_model
        base_url = env_secret(f"{prefix}_API_BASE") or None
        return cls(InferenceClient(base_url=base_url, token=token, timeout=15), model)

    def ask(self, prompt: str) -> Tuple[LoanAction, float, str]:
        # chat_completion applies each model's own chat template server-side.
        out = self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            model=self.model,
            max_tokens=200,
            temperature=0.3,
        )
        return parse_vote(out.choices[0].message.content or "")


def format_reports(sub_reports: List[SubAgentReport]) -> str:
    return "\n".join(
        f"{r.agent_name.upper()}: rec={r.recommendation} "
        f"conf={r.confidence:.2f} flags={r.key_flags}"
        for r in sub_reports
    )


def parse_vote(text: str) -> Tuple[LoanAction, float, str]:
    """
    Parse DECISION / CONFIDENCE / REASONING.

    Raises ValueError without a decision, so callers fall back to the rules
    instead of silently turning a garbled reply into a REJECT.
    """
    decision = re.search(
        r"DECISION[^\w]*(APPROVE|REJECT|REQUEST_MORE_INFO)\b", text, re.IGNORECASE
    )
    if not decision:
        raise ValueError("no DECISION in model reply")

    confidence = 0.5
    conf = re.search(r"CONFIDENCE[^\w]*(\d+(?:\.\d+)?|\.\d+)\s*(%?)", text, re.IGNORECASE)
    if conf:
        confidence = float(conf.group(1))
        if conf.group(2) or confidence > 1.0:
            confidence /= 100.0
        confidence = min(confidence, 1.0)

    reason = re.search(r"REASONING[^\w]*(.+)", text, re.IGNORECASE | re.DOTALL)
    return (
        LoanAction(decision.group(1).upper()),
        confidence,
        reason.group(1).strip() if reason else text.strip(),
    )
