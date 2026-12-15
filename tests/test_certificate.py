import math

import numpy as np
import pytest

from brain import certificate as cert_module
from brain.certificate import (
    Certificate,
    LogisticScore,
    RiskMonitor,
    certify,
    log_wealth,
    rejects,
    vote_propensity,
)
from env.action import LoanAction
from env.data_generator import SyntheticDataGenerator
from env.loan_env import LoanApprovalEnv
from server import decision as service
from server.decision import decide_application


def test_betting_test_keeps_its_promise():
    """On the boundary (risk exactly alpha) it may reject at most delta of the time."""
    rng = np.random.default_rng(0)
    alpha, delta, weight = 0.1, 0.1, 3.0
    false_certificates = 0
    for _ in range(1000):
        funded = rng.random(800) < 1 / weight
        z = funded * weight * ((rng.random(800) < alpha) - alpha)
        false_certificates += rejects(z, (1 - alpha) * weight, delta)
    assert false_certificates / 1000 <= delta


def test_betting_test_has_power_and_handles_nothing():
    rng = np.random.default_rng(0)
    assert rejects((rng.random(2000) < 0.03) - 0.1, 0.9, 0.1)
    assert not rejects(np.array([]), 0.9, 0.1)
    # A stake may never be able to lose everything.
    assert np.isfinite(log_wealth(np.array([-0.1] * 50 + [0.9] * 5), 0.9)).all()


def test_chair_probabilities(applicant):
    env = LoanApprovalEnv("hard", use_llm=False, log_dissent=False)
    generator = SyntheticDataGenerator(1)
    for _ in range(50):
        env.set_observation(generator.generate().obs)
        council = env.get_council_recommendation()
        probs = {a: vote_propensity(council, a) for a in LoanAction}
        assert sum(probs.values()) == pytest.approx(1)
        for action, p in probs.items():
            voted = action.value in council.vote_breakdown.values()
            assert (p >= 0.1 - 1e-9) if voted else p == 0


def synthetic_book(n=12_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    risk = 1 / (1 + np.exp(2.2 - 1.2 * x[:, 0]))
    propensity = np.clip(0.9 - 0.2 * x[:, 0], 0.25, 1.0)  # riskier loans were funded less
    return x, risk, 1 / propensity, rng.random(n) < propensity, rng.random(n) < risk


def test_certificate_controls_true_risk_and_never_reads_hidden_outcomes():
    x, risk, weights, funded, defaulted = synthetic_book()
    cert = certify(x, weights, funded, defaulted, alpha=0.1, delta=0.1)
    kept = cert.score(x) <= cert.threshold
    assert 0.2 < kept.mean() < 1 and risk[kept].mean() <= 0.1

    poisoned = np.where(funded, defaulted, 1 - defaulted)
    again = certify(x, weights, funded, poisoned, alpha=0.1, delta=0.1)
    assert again.threshold == cert.threshold


def test_impossible_target_certifies_nothing():
    x, _, weights, funded, defaulted = synthetic_book(2000)
    cert = certify(x, weights, funded, defaulted, alpha=0.001, delta=0.1)
    assert cert.threshold is None and not cert.covers(x[0], 1.0)


def test_constant_features_cannot_move_the_score():
    x = np.column_stack([np.random.default_rng(0).normal(size=500), np.zeros(500)])
    score = LogisticScore.fit(x, x[:, 0] > 0.5)
    assert score(np.array([0.3, 99.0])) == score(np.array([0.3, 0.0]))


def test_certificate_is_bound_to_the_engine(tmp_path, monkeypatch):
    x, _, weights, funded, defaulted = synthetic_book()
    cert, path = certify(x, weights, funded, defaulted), str(tmp_path / "c.json")
    cert.save(path, {})
    loaded = Certificate.load(path)
    assert loaded.threshold == cert.threshold
    assert loaded.score(x[:5]) == pytest.approx(cert.score(x[:5]))
    monkeypatch.setattr(cert_module, "engine_fingerprint", lambda: "other weights")
    assert Certificate.load(path) is None
    assert Certificate.load(str(tmp_path / "missing.json")) is None


def test_monitor():
    rng = np.random.default_rng(0)
    quiet, loud = RiskMonitor(0.1), RiskMonitor(0.1)
    for _ in range(1000):
        quiet.update(rng.random() < 0.08)
        loud.update(rng.random() < 0.25)
    assert loud.alarm and not quiet.alarm
    assert math.isfinite(quiet.wealth)


def test_review_routing(applicant, monkeypatch):
    safe = applicant(credit_score=800, previous_defaults=0)
    assert decide_application(safe).needs_review is False
    assert "Certified" in decide_application(safe).review_note
    assert decide_application(safe, documents_verified=True).needs_review
    emphasis = {"RiskAgent": 2.0, "FraudAgent": 1.0, "PolicyAgent": 1.0}
    assert decide_application(safe, multipliers=emphasis).needs_review
    monkeypatch.setattr(service, "certificate", None)
    assert decide_application(safe).needs_review


def test_some_approvals_are_held_back():
    generator = SyntheticDataGenerator(80_000)
    decisions = [decide_application(generator.generate().obs) for _ in range(400)]
    council_approvals = [
        d for d in decisions if d.action == LoanAction.APPROVE and d.decided_by == "learned_weights"
    ]
    held = sum(d.needs_review for d in council_approvals)
    assert 0 < held < len(council_approvals)
    assert not any(d.needs_review for d in decisions if d.action != LoanAction.APPROVE)
