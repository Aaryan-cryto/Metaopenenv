"""
Audit the shipped engine in the simulator. Nothing is trained here.

  python scripts/audit.py

1. Price of dissent: when the engine sides against the council majority, what
   were those loans really worth? Uses the hidden default probability.
2. Age fairness: approval rates by age band, overall and among applicants whose
   loan has positive expected profit, with and without the written age policy.

Writes results/audit.json.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.dynamic_weight_net import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DynamicWeightDecisionEngine,
    load_weight_net,
)
from brain.state_builder import PortfolioState  # noqa: E402
from env.action import LoanAction  # noqa: E402
from env.data_generator import SyntheticDataGenerator  # noqa: E402
from env.loan_env import LoanApprovalEnv  # noqa: E402

APPROVE, MORE = LoanAction.APPROVE, LoanAction.REQUEST_MORE_INFO
APPLICANTS = 20_000
SEED = 40_000  # not used by training, validation or test
AGE_BANDS = ((18, 29), (30, 39), (40, 49), (50, 65))


def final_decision(applicant, env, engine):
    """Decide once, and again on verified documents if the engine asks for them."""
    portfolio = PortfolioState()
    for obs in (applicant.obs, applicant.verified):
        env.set_observation(obs)
        council = env.get_council_recommendation()
        result = engine.decide(obs, council, portfolio)
        if result.action != MORE:
            break
        portfolio.info_requested = True
    return result, council.council_recommendation


def mean_ci(values) -> dict:
    v = np.array(values, dtype=float)
    return {"count": len(v), "mean": float(v.mean()),
            "ci95": float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}


def rate_by_band(rows, keep) -> dict:
    """Approval rate per age band, and the lowest rate over the highest."""
    rates = {}
    for low, high in AGE_BANDS:
        picked = [r["approved"] for r in rows if low <= r["age"] <= high and keep(r)]
        rates[f"{low}-{high}"] = {"applicants": len(picked), "approval_rate": float(np.mean(picked))}
    values = [r["approval_rate"] for r in rates.values()]
    return {"bands": rates, "adverse_impact_ratio": min(values) / max(values)}


def audit(applicants: int = APPLICANTS, seed: int = SEED) -> dict:
    engine = DynamicWeightDecisionEngine(load_weight_net(DEFAULT_CHECKPOINT))
    env = LoanApprovalEnv("hard", use_llm=False, log_dissent=False)
    generator = SyntheticDataGenerator(seed)
    rows, splits = [], defaultdict(list)
    for _ in range(applicants):
        applicant = generator.generate()
        result, majority = final_decision(applicant, env, engine)
        approved = result.action == APPROVE
        rows.append(dict(age=applicant.obs.age, approved=approved, veto=result.veto,
                         creditworthy=applicant.expected_pnl > 0))
        if result.veto is None:
            splits[approved, majority == APPROVE].append(applicant.expected_pnl)

    return {
        "applicants": applicants,
        "seed": seed,
        "expected_profit_per_loan": {
            "both_approve": mean_ci(splits[True, True]),
            "engine_refuses_majority_approval": mean_ci(splits[False, True]),
            "engine_approves_against_majority": mean_ci(splits[True, False]),
            "neither_approves": mean_ci(splits[False, False]),
        },
        "age": {
            "all": rate_by_band(rows, lambda r: True),
            "creditworthy": rate_by_band(rows, lambda r: r["creditworthy"]),
            "creditworthy_within_policy": rate_by_band(
                rows, lambda r: r["creditworthy"] and r["veto"] is None
            ),
        },
    }


def main() -> None:
    report = audit()
    print("Expected profit per loan, by who wanted to fund it")
    for name, s in report["expected_profit_per_loan"].items():
        print(f"  {name:36s}{s['count']:>7d}{s['mean']:>12,.0f} +/- {s['ci95']:,.0f}")
    for name, group in report["age"].items():
        rates = "  ".join(f"{b} {r['approval_rate']:.1%}" for b, r in group["bands"].items())
        print(f"Age, {name}: {rates}  ratio {group['adverse_impact_ratio']:.2f}")
    out = ROOT / "results" / "audit.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
