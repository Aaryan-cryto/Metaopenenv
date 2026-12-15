import pytest
from pydantic import ValidationError

from agents.council.llm import parse_vote
from agents.voting import DISSENT_LOG_PATH, read_dissent_log
from brain.reward_shaper import calculate_shaped_reward
from brain.state_builder import STATE_DIM, PortfolioState, build_state_vector
from env import portfolio_env
from env.action import LoanAction
from env.data_generator import SyntheticDataGenerator
from env.grader import HardGrader, is_mortgage_mode
from env.loan_env import LoanApprovalEnv
from env.portfolio_env import INFO_COST, REWARD_SCALE, START_CAPITAL, PortfolioLendingEnv

APPROVE, REJECT, MORE = LoanAction.APPROVE, LoanAction.REJECT, LoanAction.REQUEST_MORE_INFO


@pytest.mark.parametrize("bad", [
    {"loan_term": 0}, {"income": 0}, {"loan_amount": -1}, {"credit_score": 10_000},
    {"application_consistency": 1.5}, {"income": float("nan")}, {"bank_kyc_status": "MAYBE"},
])
def test_impossible_applicants_are_rejected(applicant, bad):
    with pytest.raises(ValidationError):
        applicant(**bad)


def test_generator_is_seeded_and_populated():
    a = [SyntheticDataGenerator(3).generate() for _ in range(1)]
    b = [SyntheticDataGenerator(3).generate() for _ in range(1)]
    assert a == b
    many = [g.generate() for g in [SyntheticDataGenerator(0)] for _ in range(2000)]
    assert 0.08 < sum(x.is_fraud for x in many) / 2000 < 0.16
    assert 0.15 < sum(x.will_default for x in many) / 2000 < 0.35


@pytest.mark.parametrize("task", ["easy", "medium", "hard"])
def test_rubric_episode(task):
    env = LoanApprovalEnv(task, seed=1, use_llm=False, log_dissent=False)
    with pytest.raises(RuntimeError):
        env.step(REJECT)
    assert env.reset() is not None
    _, reward, done, info = env.step(REJECT)
    assert done and -1 <= reward <= 1 and info["reason"]
    with pytest.raises(RuntimeError):
        env.step(REJECT)


def test_failed_kyc_never_earns_approval_reward(applicant):
    obs = applicant(bank_kyc_status="FAILED", mortgage_value=900_000)
    assert not is_mortgage_mode(obs)
    assert calculate_shaped_reward(obs, "APPROVE", "hard") == 0.0
    assert calculate_shaped_reward(obs, "REJECT", "hard") > 0
    assert HardGrader().grade(obs, APPROVE, "LOW", "HIGH").score == -1.0


def test_three_way_split_is_cautious(applicant):
    # Risk desk sees approve, review and reject: it must not default to approve.
    env = LoanApprovalEnv("hard", use_llm=False, log_dissent=False)
    reports = env.desks["risk"][0].analyze(applicant())
    split = [reports.model_copy(update={"recommendation": r}) for r in ("APPROVE", "REVIEW", "REJECT")]
    assert env.heads["risk"].evaluate(applicant(), split, "").decision == MORE


def test_state_vector_is_bounded(applicant):
    env = LoanApprovalEnv("hard", use_llm=False, log_dissent=False)
    obs = applicant(income=9e9, loan_amount=9e9, loan_term=400)
    env.set_observation(obs)
    state = build_state_vector(obs, env.get_council_recommendation(), PortfolioState())
    assert state.shape == (STATE_DIM,) and state.min() >= 0 and state.max() <= 1


def test_dissent_log_appends():
    env = LoanApprovalEnv("hard", seed=0, use_llm=False, log_dissent=True)
    for _ in range(20):
        env.reset()
        env.get_council_recommendation()
    entries = read_dissent_log(limit=1000)
    assert entries and len(read_dissent_log(limit=2)) == 2
    assert read_dissent_log(limit=2) == entries[-2:]
    assert read_dissent_log("missing.jsonl") == []
    assert DISSENT_LOG_PATH.endswith(".jsonl")


def test_portfolio_accounting():
    env = PortfolioLendingEnv(seed=5)
    env.reset()
    total, done = 0.0, False
    while not done:
        _, reward, done, info = env.step(APPROVE)
        total += reward
        assert info["free_capital"] >= 0
    assert info["profit"] == pytest.approx(total * REWARD_SCALE)
    assert info["profit"] == pytest.approx(env.equity - START_CAPITAL)


def test_loan_larger_than_free_capital_is_declined():
    env = PortfolioLendingEnv(seed=5)
    env.reset()
    env.portfolio.current_capital = 1.0
    _, reward, _, info = env.step(APPROVE)
    assert reward == 0 and "defaulted" not in info and "capital" in info["reason"]


def test_more_info_resolves_kyc_once():
    env = PortfolioLendingEnv(seed=0)
    env.reset()
    while env.current_obs.bank_kyc_status != "PENDING":
        env.step(REJECT)
    position, loan = env.position, env.current_obs.loan_amount
    obs, reward, done, _ = env.step(MORE)
    assert obs.bank_kyc_status != "PENDING" and obs.loan_amount == loan
    assert env.position == position and reward == -INFO_COST / REWARD_SCALE and not done
    env.step(MORE)
    assert env.position == position + 1 and not env.portfolio.info_requested


def test_ruin_ends_the_episode(monkeypatch):
    monkeypatch.setattr(portfolio_env, "RUIN_FRACTION", 2.0)
    env = PortfolioLendingEnv(seed=1)
    env.reset()
    assert env.step(REJECT)[2]


@pytest.mark.parametrize("text,vote,confidence", [
    ("DECISION: APPROVE\nCONFIDENCE: 0.8\nREASONING: ok", APPROVE, 0.8),
    ("**DECISION:** reject\nCONFIDENCE: 85%\nREASONING: no", REJECT, 0.85),
    ("DECISION: REQUEST_MORE_INFO\nCONFIDENCE: 0.9.", MORE, 0.9),
])
def test_parse_vote(text, vote, confidence):
    decision, conf, _ = parse_vote(text)
    assert decision == vote and conf == pytest.approx(confidence)


def test_garbled_llm_reply_falls_back_to_rules(applicant):
    class Garbled:
        def ask(self, prompt):
            return parse_vote("I cannot help with that.")

    env = LoanApprovalEnv("hard", use_llm=False, log_dissent=False)
    env.heads["risk"].llm = Garbled()
    env.set_observation(applicant())
    council = env.get_council_recommendation()
    assert council.agent_source["RiskAgent"] == "rules"
    assert council.vote_breakdown["RiskAgent"] == "APPROVE"
