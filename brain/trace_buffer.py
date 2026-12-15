"""
Append-only decision log.

One JSON line per decision with everything needed to replay the vote: the
normalized state (no raw applicant fields), each head's vote and confidence,
the weights, and the result. Lines are written immediately, so a crash cannot
lose decisions that were already shown to a user.
"""

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List


@dataclass
class TraceRecord:
    decision_id: str
    state: List[float]
    final_action: str
    decided_by: str
    reward: float
    head_votes: Dict[str, str]
    head_confidences: Dict[str, float]
    head_sources: Dict[str, str]
    weights: Dict[str, float]
    action_scores: Dict[str, float]


class TraceLog:
    def __init__(self, path: str = "logs/rl_trace.jsonl", enabled: bool = True):
        self.path = path
        self.enabled = enabled

    def append(self, record: TraceRecord) -> None:
        if not self.enabled:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        row = {"timestamp": datetime.now(timezone.utc).isoformat(), **asdict(record)}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
