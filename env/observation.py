"""
Observation model for the Loan Approval Environment.

Uses Pydantic v2 with frozen immutability.
Ranges reject impossible values only (negative income, a zero-year term,
NaN or infinity). Unusually large loans are allowed for stress testing.

RULE: Financial fields → RiskAgent and PolicyAgent only.
RULE: Behavioral fields → FraudAgent only.
This separation is enforced by prompt content in head agents.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LoanObservation(BaseModel):
    """
    Immutable observation representing a single loan applicant.

    Financial Fields (15):
        Used by RiskAgent and PolicyAgent sub-agents/heads.
    Behavioral and KYC Fields (4):
        Used by FraudAgent sub-agents/heads only.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    # ── Financial Fields ─────────────────────────────────────
    income: float = Field(gt=0, description="Annual income in currency units")
    credit_score: int = Field(ge=300, le=900, description="Credit bureau score")
    employment_years: int = Field(ge=0, description="Years of continuous employment")
    loan_amount: float = Field(gt=0, description="Requested loan amount")
    loan_type: Literal["Personal", "Business", "Mortgage", "Auto", "Student", "Home/Land"] = Field(
        description="The category or purpose of the requested loan"
    )
    mortgage_value: float = Field(ge=0, description="Existing mortgage/collateral value")
    loan_term: int = Field(ge=1, description="Loan term in years")
    existing_debt: float = Field(ge=0, description="Total existing debt obligations")
    age: int = Field(ge=18, le=120, description="Applicant age")
    monthly_expenses: float = Field(ge=0, description="Monthly recurring expenses")
    num_dependents: int = Field(ge=0, description="Number of financial dependents")
    previous_defaults: int = Field(ge=0, description="Count of previous loan defaults")
    gst_registered: bool = Field(description="Whether the applicant is GST registered")
    itr_filed_years: int = Field(ge=0, description="Years of income tax returns filed")
    customer_score: float = Field(ge=0, le=1, description="Internal loyalty/customer score")

    # ── Behavioral Fields ────────────────────────────────────
    spending_volatility: float = Field(ge=0, le=1, description="Variance in spending patterns")
    loan_purpose_clarity: float = Field(ge=0, le=1, description="Clarity of stated loan purpose")
    application_consistency: float = Field(ge=0, le=1, description="Consistency across application fields")
    bank_kyc_status: Literal["VERIFIED", "PENDING", "FAILED"] = Field(
        description="Whether bank KYC verification is verified, pending, or failed"
    )
