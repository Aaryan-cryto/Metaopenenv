"""
Certify the engine from an old lender's book, and test whether certificates hold.

  python scripts/certify.py                  # build checkpoints/certificate.json
  python scripts/certify.py --experiments    # repeated trials, results/certificate.json

The book is simulated, so the true default rate of every certified rule is known
and broken promises can be counted.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import env.data_generator as simulator  # noqa: E402
from brain.certificate import (  # noqa: E402
    DEFAULT_CERTIFICATE,
    MAX_WEIGHT,
    certify,
    choose_threshold,
    detection_delay,
    risk_features,
    vote_propensity,
)
from brain.dynamic_weight_net import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DynamicWeightDecisionEngine,
    load_weight_net,
    veto_reason,
)
from brain.state_builder import PortfolioState  # noqa: E402
from env.action import LoanAction  # noqa: E402
from env.grader import is_mortgage_mode  # noqa: E402
from env.loan_env import LoanApprovalEnv  # noqa: E402

APPROVE = LoanAction.APPROVE
ALPHA, DELTA = 0.10, 0.10
AUDIT_RATE = 0.10
POOL, POOL_SEED = 80_000, 900_000
BOOK = 25_000
TRIALS = 500


def build_pool(n: int, seed: int) -> dict:
    """First looks at `n` applicants who reach the council, with the hidden truth."""
    engine = DynamicWeightDecisionEngine(load_weight_net(DEFAULT_CHECKPOINT))
    env = LoanApprovalEnv("hard", use_llm=False, log_dissent=False)
    generator = simulator.SyntheticDataGenerator(seed)
    rows = []
    while len(rows) < n:
        applicant = generator.generate()
        obs = applicant.obs
        if is_mortgage_mode(obs):
            continue
        env.set_observation(obs)
        council, portfolio = env.get_council_recommendation(), PortfolioState()
        result = engine.decide(obs, council, portfolio)
        allowed = veto_reason(obs) is None
        rows.append((
            risk_features(obs, council, portfolio, result),
            result.action == APPROVE,
            allowed * vote_propensity(council, APPROVE),
            allowed and council.council_recommendation == APPROVE,
            allowed,
            sum(v == APPROVE.value for v in council.vote_breakdown.values()),
            result.weighted_action_scores[APPROVE.value],
            applicant.default_prob,
            applicant.expected_pnl,
            obs.loan_amount,
        ))
    names = ("features", "engine", "chair", "majority", "allowed", "agree", "trust",
             "default_prob", "pnl", "loan")
    return {name: np.array(column) for name, column in zip(names, zip(*rows))}


def draw_book(pool: dict, n: int, rng, design: str) -> dict:
    """
    One old book of `n` applicants, reduced to those the new engine approves.
    chair: a random desk decides. majority: the old vote, no randomness.
    audit: the old vote, plus a random share of everyone else it may legally fund.
    full: every outcome is known, which no lender has.
    """
    i = rng.integers(0, len(pool["engine"]), n)
    i = i[pool["engine"][i]]
    propensity = {
        "chair": pool["chair"][i],
        "majority": np.where(pool["majority"][i], 1.0, 0.0),
        "audit": np.where(pool["majority"][i], 1.0, AUDIT_RATE),
        "full": np.ones(len(i)),
    }[design]
    return dict(
        i=i,
        funded=rng.random(len(i)) < propensity,
        weights=1 / np.maximum(propensity, 1e-9),
        defaulted=rng.random(len(i)) < pool["default_prob"][i],
    )


def certified_set(pool: dict, book: dict, method: str, alpha: float, rng) -> np.ndarray:
    """Mask over the pool of the approvals that `method` would automate."""
    i, funded, defaulted = book["i"], book["funded"], book["defaulted"]
    engine = pool["engine"]
    if method in ("agree", "trust"):
        # Vote counts or learned trust as the score, same weights and test as ours.
        scores = -(pool["agree"] + 1e-3 * pool["trust"]) if method == "agree" else -pool["trust"]
        z = np.where(funded, book["weights"] * (defaulted - alpha), 0.0)
        n = len(i)
        t = choose_threshold(scores[i].astype(float), z, slice(0, n // 3), slice(n // 3, n),
                             (1 - alpha) * MAX_WEIGHT, DELTA)
        return engine & (scores <= t) if t is not None else np.zeros(len(engine), bool)

    features, weights = pool["features"], book["weights"]
    if method == "applicant_only":
        features = features[:, :18]
    if method == "unweighted":
        # Treat the funded loans as if they were a random sample of approvals.
        i, defaulted = i[funded], defaulted[funded]
        funded, weights = np.ones(len(i), bool), np.ones(len(i))
    cert = certify(
        features[i], weights, funded, defaulted, alpha, DELTA,
        max_weight=1 / AUDIT_RATE if method == "audited" else MAX_WEIGHT,
    )
    if cert.threshold is None:
        return np.zeros(len(engine), bool)
    mask = engine & (cert.score(features) <= cert.threshold)
    if method == "certified":
        mask &= pool["chair"] >= 1 / MAX_WEIGHT
    return mask


def trial_summary(pool: dict, design: str, method: str, n: int, alpha: float, trials: int, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    share, rate, profit = [], [], []
    for _ in range(trials):
        mask = certified_set(pool, draw_book(pool, n, rng, design), method, alpha, rng)
        share.append(mask.sum() / pool["engine"].sum())
        rate.append(pool["default_prob"][mask].mean() if mask.any() else 0.0)
        profit.append(pool["pnl"][mask].sum() / len(mask) * 1000)
    share, rate = np.array(share), np.array(rate)
    return {
        "broken_promises": float((rate > alpha).mean()),
        "approvals_automated": float(share.mean()),
        "default_rate": float(rate[share > 0].mean()) if (share > 0).any() else None,
        "nothing_certified": float((share == 0).mean()),
        "profit_per_1000_applicants": float(np.mean(profit)),
    }


def collection_cost(pool: dict) -> dict:
    """First-look profit per 1,000 applicants while the book is being collected."""
    none = pool["allowed"] & (pool["agree"] == 0)
    fund = {
        "majority": pool["majority"].astype(float),
        "chair": pool["chair"],
        "audit": np.where(pool["majority"], 1.0, AUDIT_RATE * pool["allowed"]),
    }
    return {
        name: {
            "profit_per_1000": float((f * pool["pnl"]).mean() * 1000),
            "funded_per_1000": float(f.mean() * 1000),
            "funded_that_no_desk_approved_per_1000": float((f * none).mean() * 1000),
        }
        for name, f in fund.items()
    }


def shift_test(pool: dict, certificate, trials: int = 300) -> dict:
    """Does the monitor notice a changed world, and stay quiet in an unchanged one?"""

    def changed(name: str, value: float) -> dict:
        original = getattr(simulator, name)
        setattr(simulator, name, value)
        try:
            return build_pool(20_000, POOL_SEED + 1)
        finally:
            setattr(simulator, name, original)

    worlds = {
        "no_change": pool,
        "fraud_doubles": changed("FRAUD_RATE", 2 * simulator.FRAUD_RATE),
        "recession": changed("BASE_DEFAULT_LOGIT", simulator.BASE_DEFAULT_LOGIT + 1.0),
    }
    out, rng = {}, np.random.default_rng(0)
    for name, p in worlds.items():
        mask = p["engine"] & (certificate.score(p["features"]) <= certificate.threshold)
        risk = p["default_prob"][mask]
        delays = [
            detection_delay(rng.random(2000) < rng.choice(risk, 2000), certificate.alpha, certificate.delta)
            for _ in range(trials)
        ]
        caught = [d for d in delays if d is not None]
        out[name] = {
            "true_default_rate": float(risk.mean()),
            "alarms_within_2000_loans": len(caught) / trials,
            "median_loans_to_alarm": float(np.median(caught)) if caught else None,
        }
    return out


def ship(pool: dict):
    """The certificate used by the app, from one simulated book."""
    book = draw_book(pool, BOOK, np.random.default_rng(7), "chair")
    return certify(pool["features"][book["i"]], book["weights"], book["funded"],
                   book["defaulted"], ALPHA, DELTA, applicants=BOOK)


def plot(report: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return
    names = list(report["designs"])[::-1]
    broken = [100 * report["designs"][n]["broken_promises"] for n in names]
    automated = [100 * report["designs"][n]["approvals_automated"] for n in names]
    colors = ["#1f6f8b" if "ours" in n else "#b8c4cc" for n in names]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, values, title in ((left, broken, "Broken promises, % of trials (limit 10)"),
                              (right, automated, "Approvals automated, %")):
        ax.barh(names, values, color=colors)
        for y, v in enumerate(values):
            ax.text(v, y, f" {v:.1f}", va="center")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlim(0, max(values) * 1.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
    left.axvline(100 * DELTA, color="#a8480f", ls="--", lw=1)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "certificate.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", action="store_true")
    ap.add_argument("--trials", type=int, default=TRIALS)
    args = ap.parse_args()

    pool = build_pool(POOL, POOL_SEED)
    certificate = ship(pool)
    mask = pool["engine"] & (certificate.score(pool["features"]) <= certificate.threshold)
    facts = {
        "approvals_automated": float(mask.sum() / pool["engine"].sum()),
        "true_default_rate": float(pool["default_prob"][mask].mean()),
        "default_rate_without_certificate": float(pool["default_prob"][pool["engine"]].mean()),
        "default_rate_of_held_back": float(pool["default_prob"][pool["engine"] & ~mask].mean()),
        "held_back_per_1000_applicants": float((pool["engine"] & ~mask).mean() * 1000),
    }
    certificate.save(DEFAULT_CERTIFICATE, {"book": "simulated rotating chair", **facts})
    print(f"certificate from {BOOK} applicants, {certificate.funded} usable funded loans: {facts}")
    if not args.experiments:
        return

    report = {"alpha": ALPHA, "delta": DELTA, "trials": args.trials, "shipped": facts,
              "designs": {}, "book_size": {}, "scores": {}}
    runs = [("designs", "chair, weighted (ours)", "chair", "certified", BOOK, ALPHA),
            ("designs", "chair, unweighted", "chair", "unweighted", BOOK, ALPHA),
            ("designs", "majority book, unweighted", "majority", "unweighted", BOOK, ALPHA),
            ("designs", "random audit, weighted", "audit", "audited", BOOK, ALPHA),
            ("designs", "all outcomes known", "full", "full", BOOK, ALPHA)]
    runs += [("book_size", f"{n}", "chair", "certified", n, ALPHA) for n in (5_000, 10_000, 25_000, 50_000)]
    runs += [("book_size", f"{BOOK}, alpha 0.08", "chair", "certified", BOOK, 0.08)]
    runs += [("scores", m, "chair", m, BOOK, ALPHA) for m in ("certified", "applicant_only", "trust", "agree")]
    for group, label, design, method, n, alpha in runs:
        s = report[group][label] = trial_summary(pool, design, method, n, alpha, args.trials)
        print(f"{group:10s}{label:28s} broken {s['broken_promises']:.3f}  automated "
              f"{s['approvals_automated']:.3f}  default {s['default_rate'] or 0:.3f}  "
              f"none {s['nothing_certified']:.2f}  profit {s['profit_per_1000_applicants']:,.0f}", flush=True)
    new = pool["engine"] & ~pool["majority"]
    report["never_seen_by_majority_book"] = {
        "share_of_engine_approvals": float(new.sum() / pool["engine"].sum()),
        "default_rate": float(pool["default_prob"][new].mean()),
    }
    report["collection_cost"] = collection_cost(pool)
    report["shift"] = shift_test(pool, certificate)
    print(json.dumps({k: report[k] for k in ("collection_cost", "shift")}, indent=1))
    (ROOT / "results" / "certificate.json").write_text(json.dumps(report, indent=2))
    plot(report)


if __name__ == "__main__":
    main()
