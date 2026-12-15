import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Set before any import: tests never reach an LLM or write into the repo's logs.
for name in ("HF_TOKEN", "RISK_API_KEY", "FRAUD_API_KEY", "POLICY_API_KEY", "APP_API_KEY"):
    os.environ[name] = ""
os.environ["RL_TRACE_ENABLED"] = "false"

import pytest  # noqa: E402

from env.observation import LoanObservation  # noqa: E402

CLEAN = dict(
    income=80_000, credit_score=720, employment_years=10, loan_amount=200_000,
    loan_type="Personal", mortgage_value=230_000, loan_term=15, existing_debt=10_000,
    age=35, monthly_expenses=2_500, num_dependents=0, previous_defaults=0,
    gst_registered=True, itr_filed_years=8, customer_score=0.85,
    spending_volatility=0.3, loan_purpose_clarity=0.8, application_consistency=0.9,
    bank_kyc_status="VERIFIED",
)


@pytest.fixture(autouse=True)
def in_tmp_dir(tmp_path, monkeypatch):
    """Relative log paths land in a throwaway directory."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def applicant():
    return lambda **changes: LoanObservation(**{**CLEAN, **changes})
