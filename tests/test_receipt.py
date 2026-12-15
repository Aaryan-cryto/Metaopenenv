import json

import pytest

from env.action import LoanAction
from env.data_generator import SyntheticDataGenerator
from env.grader import is_strong_fraud
from scripts.audit import audit
from server import decision as service
from server.decision import decide_application

APPROVE, REJECT = LoanAction.APPROVE, LoanAction.REJECT


def test_receipts_tell_the_truth():
    """Every pivot and every suggested change is replayed through the real pipeline."""
    generator = SyntheticDataGenerator(60_000)
    pivots = changes = 0
    for _ in range(150):
        obs = generator.generate().obs
        decision = decide_application(obs)
        assert decision.receipt.reasons
        for desk, outcome in decision.receipt.pivotal.items():
            assert outcome != decision.action
            assert decide_application(obs, multipliers={desk: 0.0}).action == outcome
            pivots += 1
        for item in decision.receipt.recourse:
            assert decision.action != APPROVE and not is_strong_fraud(obs)
            changed = obs.model_copy(update={item.field: item.needed})
            assert decide_application(changed).action == APPROVE
            changes += 1
    assert pivots > 10 and changes > 10


def test_dissenter_is_pivotal_and_fraud_gets_no_coaching(applicant):
    suspicious = applicant(
        mortgage_value=0, loan_amount=480_000, income=90_000, spending_volatility=0.81,
        application_consistency=0.27, bank_kyc_status="PENDING",
    )
    decision = decide_application(suspicious)
    assert decision.action == REJECT
    assert "FraudAgent" in decision.receipt.pivotal
    assert decision.receipt.recourse == []


def test_policy_veto_names_the_rule_and_the_fix(applicant):
    receipt = decide_application(applicant(loan_term=30)).receipt
    assert receipt.reasons == ["Loan term of 30 years is over the 25-year limit."]
    term = next(r for r in receipt.recourse if r.field == "loan_term")
    assert term.needed == 25
    too_old = decide_application(applicant(age=64)).receipt
    assert "64" in too_old.reasons[0] and too_old.recourse == []


def test_failed_kyc_receipt(applicant):
    receipt = decide_application(applicant(bank_kyc_status="FAILED")).receipt
    assert receipt.reasons == ["Bank KYC verification failed."]
    assert not receipt.pivotal and not receipt.recourse


@pytest.mark.parametrize("collateral,decided_by", [
    (900_000, "mortgage_mode"), (230_000, "learned_weights"),
])
def test_every_decision_is_traced(applicant, tmp_path, monkeypatch, collateral, decided_by):
    monkeypatch.setattr(service.trace_log, "enabled", True)
    monkeypatch.setattr(service.trace_log, "path", str(tmp_path / "t.jsonl"))
    decision = decide_application(applicant(mortgage_value=collateral))
    row = json.loads((tmp_path / "t.jsonl").read_text())
    assert row["decision_id"] == decision.decision_id and row["decided_by"] == decided_by


def test_audit_report():
    report = audit(applicants=1500, seed=70_000)
    loans = report["expected_profit_per_loan"]
    assert sum(s["count"] for s in loans.values()) < 1500  # vetoed applicants are left out
    assert loans["engine_refuses_majority_approval"]["mean"] < loans["both_approve"]["mean"]
    for group in report["age"].values():
        assert 0 <= group["adverse_impact_ratio"] <= 1
