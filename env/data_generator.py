"""
Synthetic loan applicants with a hidden ground truth.

The agent only ever sees `Applicant.obs`. Whether the applicant is a fraudster
and whether the loan would default are latent: they are drawn from a causal
model that is deliberately NOT the rubric in env/grader.py, so a policy trained
on outcomes has something to learn that the hand-written rules do not encode.

All numbers here are modelling assumptions, not calibrated to a real loan book.
"""

import math
from dataclasses import dataclass

import numpy as np

from env.observation import LoanObservation

LOAN_TYPES = ("Personal", "Business", "Mortgage", "Auto", "Student", "Home/Land")
FRAUD_RATE = 0.12
BASE_DEFAULT_LOGIT = -2.1  # raise it to simulate a recession


@dataclass(frozen=True)
class Applicant:
    """One application plus the truth the agent cannot see."""

    obs: LoanObservation        # noisy first look; KYC may be PENDING
    verified: LoanObservation   # what REQUEST_MORE_INFO reveals
    is_fraud: bool
    will_default: bool
    default_prob: float

    @property
    def pnl_if_approved(self) -> float:
        """Realised profit or loss, in currency units, if the loan is funded."""
        return self._loss if self.will_default else self._gain

    @property
    def expected_pnl(self) -> float:
        """Profit if approved, averaged over the latent default probability."""
        return self.default_prob * self._loss + (1 - self.default_prob) * self._gain

    @property
    def _gain(self) -> float:
        return self.obs.loan_amount * (0.04 + 0.008 * self.obs.loan_term)

    @property
    def _loss(self) -> float:
        recovered = 0.0 if self.is_fraud else 0.7 * self.obs.mortgage_value
        return -max(0.0, self.obs.loan_amount - recovered)


class SyntheticDataGenerator:
    """Seeded applicant stream."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def generate(self) -> Applicant:
        rng = self.rng
        clip01 = lambda x: float(np.clip(x, 0.0, 1.0))  # noqa: E731

        is_fraud = bool(rng.random() < FRAUD_RATE)
        # Fraudsters present stolen or inflated financials: they look solvent.
        capacity = rng.normal(0.6 if is_fraud else 0.0, 1.0)

        income = float(np.clip(85_000 * math.exp(0.35 * capacity + rng.normal(0, 0.25)), 30_000, 200_000))
        credit_score = int(np.clip(660 + 75 * capacity + rng.normal(0, 45), 300, 850))
        age = int(np.clip(rng.normal(39, 11), 18, 65))
        employment_years = int(np.clip(rng.gamma(2.0, 4.0), 0, max(age - 18, 0)))
        loan_amount = float(np.clip(170_000 * math.exp(rng.normal(0.25 if is_fraud else 0.0, 0.55)), 50_000, 500_000))
        secured = rng.random() < 0.65
        mortgage_value = float(min(loan_amount * rng.uniform(0.5, 1.9), 700_000)) if secured else 0.0
        loan_term = int(rng.integers(5, 31))
        existing_debt = float(np.clip(income * rng.exponential(0.3), 0, 200_000))
        monthly_expenses = income / 12 * float(rng.uniform(0.25, 0.75))
        num_dependents = int(min(rng.poisson(0.7), 8))
        previous_defaults = int(min(rng.poisson(math.exp(-1.2 - 0.8 * capacity)), 5))

        # Latent repayment model.
        installment = loan_amount / (loan_term * 12)
        burden = (installment + monthly_expenses) / (income / 12) + 0.3 * existing_debt / income
        logit = (
            BASE_DEFAULT_LOGIT
            - 1.0 * (credit_score - 660) / 75
            + 2.2 * (burden - 0.75)
            + 0.5 * previous_defaults
            - 0.04 * min(employment_years, 15)
            - (0.5 if mortgage_value > loan_amount else 0.0)
        )
        default_prob = 0.92 if is_fraud else 1 / (1 + math.exp(-logit))

        # Behavioural truth, then a noisy first look at it.
        if is_fraud:
            consistency, volatility, clarity = rng.beta(3, 4), rng.beta(5, 3), rng.beta(3, 3)
            kyc = "FAILED" if rng.random() < 0.65 else "VERIFIED"
        else:
            consistency, volatility, clarity = rng.beta(8, 2.5), rng.beta(2.5, 4), rng.beta(6, 2)
            kyc = "FAILED" if rng.random() < 0.01 else "VERIFIED"
        pending = rng.random() < (0.5 if is_fraud else 0.2)
        noise = rng.normal(0, 0.15, size=3)

        common = dict(
            income=income, credit_score=credit_score, employment_years=employment_years,
            loan_amount=loan_amount, loan_type=str(rng.choice(LOAN_TYPES)),
            mortgage_value=mortgage_value, loan_term=loan_term, existing_debt=existing_debt,
            age=age, monthly_expenses=monthly_expenses, num_dependents=num_dependents,
            previous_defaults=previous_defaults,
            gst_registered=bool(rng.random() < (0.4 if income > 80_000 else 0.1)),
            itr_filed_years=int(min(rng.poisson(0.6 * employment_years + 1), 20)),
            customer_score=clip01(0.6 + 0.12 * capacity - 0.1 * previous_defaults + rng.normal(0, 0.15)),
        )
        return Applicant(
            obs=LoanObservation(
                **common,
                application_consistency=clip01(consistency + noise[0]),
                spending_volatility=clip01(volatility + noise[1]),
                loan_purpose_clarity=clip01(clarity + noise[2]),
                bank_kyc_status="PENDING" if pending else kyc,
            ),
            verified=LoanObservation(
                **common,
                application_consistency=clip01(consistency),
                spending_volatility=clip01(volatility),
                loan_purpose_clarity=clip01(clarity),
                bank_kyc_status=kyc,
            ),
            is_fraud=is_fraud,
            will_default=bool(rng.random() < default_prob),
            default_prob=default_prob,
        )
