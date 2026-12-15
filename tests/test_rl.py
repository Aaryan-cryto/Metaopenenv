import pytest
import torch

from brain.dynamic_weight_net import (
    ACTIONS,
    DEFAULT_CHECKPOINT,
    DynamicWeightDecisionEngine,
    DynamicWeightNet,
    load_weight_net,
    save_weight_net,
)
from brain.evaluation import baselines, engine_policy, run_episodes, summarize
from brain.grpo_trainer import GRPOConfig, GRPOTrainer, action_probs, returns_to_go
from brain.state_builder import PortfolioState
from env.action import LoanAction
from env.loan_env import LoanApprovalEnv


def council_for(obs):
    env = LoanApprovalEnv("hard", use_llm=False, log_dissent=False)
    env.set_observation(obs)
    return env.get_council_recommendation()


def test_action_probs_pool_agreeing_heads():
    probs = action_probs(torch.tensor([[0.2, 0.3, 0.5]]), torch.tensor([[2, 2, 0]]))
    assert torch.allclose(probs, torch.tensor([[0.5, 0.0, 0.5]]))


def test_returns_discount_by_applicant_not_by_request():
    # Two decisions on applicant 0, then one on applicant 2.
    assert returns_to_go([1.0, 1.0, 1.0], [0, 0, 2], 0.5) == [2.25, 1.25, 1.0]


def test_untrained_net_gives_equal_voice():
    weights = DynamicWeightNet()(torch.rand(4, 31), torch.rand(4, 3))
    assert torch.allclose(weights, torch.full((4, 3), 1 / 3))


def test_update_raises_probability_of_the_better_action():
    trainer = GRPOTrainer(GRPOConfig(iterations=1, beta=0.0, epochs=20))
    n = 64
    action = torch.tensor([0, 2] * (n // 2))  # head 0 votes 2, the others vote 0
    votes = torch.tensor([[2, 0, 0]]).expand(n, 3)
    state, conf = torch.rand(1, 31).expand(n, 31), torch.full((n, 3), 0.5)
    old = action_probs(trainer.net(state, conf), votes).gather(1, action[:, None]).squeeze(1)
    before = trainer.net(state, conf)[0, 0].item()
    trainer.update(dict(
        state=state, conf=conf, votes=votes, action=action, old_logp=old.log().detach(),
        advantage=torch.where(action == 2, 1.0, -1.0),
    ))
    assert trainer.net(state, conf)[0, 0].item() > before


def test_training_is_reproducible():
    def run():
        return GRPOTrainer(
            GRPOConfig(iterations=2, seeds_per_iteration=2, group_size=4)
        ).train().state_dict()

    a, b = run(), run()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_group_size_must_allow_a_baseline():
    with pytest.raises(ValueError):
        GRPOConfig(group_size=1)


def test_checkpoint_round_trip(tmp_path):
    net = GRPOTrainer(GRPOConfig(iterations=1, seeds_per_iteration=2, group_size=2)).train()
    path = str(tmp_path / "net.json")
    save_weight_net(net, path, {})
    x, c = torch.rand(3, 31), torch.rand(3, 3)
    assert torch.allclose(net(x, c), load_weight_net(path)(x, c), atol=1e-4)


@pytest.mark.parametrize("change,veto", [
    ({"bank_kyc_status": "FAILED"}, "kyc_veto"), ({"age": 62}, "policy_veto"),
    ({"loan_term": 26}, "policy_veto"), ({"age": 58, "loan_term": 13}, "policy_veto"),
])
def test_engine_veto_beats_any_multiplier(applicant, change, veto):
    obs = applicant(**change)
    result = DynamicWeightDecisionEngine().decide(
        obs, council_for(obs), PortfolioState(), {"RiskAgent": 100, "FraudAgent": 0, "PolicyAgent": 0}
    )
    assert result.veto == veto and result.action == LoanAction.REJECT


def test_multiplier_dominance_and_cautious_ties(applicant):
    obs = applicant()
    council = council_for(obs)
    council.vote_breakdown = dict(zip(council.vote_breakdown, ("APPROVE", "REJECT", "REQUEST_MORE_INFO")))
    council.agent_confidence = dict.fromkeys(council.agent_confidence, 0.5)
    engine = DynamicWeightDecisionEngine()
    only_risk = {"RiskAgent": 1, "FraudAgent": 0, "PolicyAgent": 0}
    assert engine.decide(obs, council, PortfolioState(), only_risk).action == LoanAction.APPROVE
    assert engine.decide(obs, council, PortfolioState()).action == ACTIONS[0] == LoanAction.REQUEST_MORE_INFO


def test_learned_weights_stand_down_for_llm_votes(applicant):
    obs = applicant()
    council = council_for(obs)
    net = load_weight_net(DEFAULT_CHECKPOINT)
    assert DynamicWeightDecisionEngine(net).decide(obs, council, PortfolioState()).weight_source == "learned"
    council.agent_source["RiskAgent"] = "llm"
    assert DynamicWeightDecisionEngine(net).decide(obs, council, PortfolioState()).weight_source == "confidence"


def test_shipped_checkpoint_beats_the_old_engine():
    """Regression gate on seeds used by neither training, validation nor test."""
    seeds = range(30_000, 30_100)
    trained = engine_policy(DynamicWeightDecisionEngine(load_weight_net(DEFAULT_CHECKPOINT)))
    ours = summarize(run_episodes(trained, seeds))["mean_profit"]
    for name in ("confidence_weighted", "council_majority", "fraud_desk_only"):
        assert ours > summarize(run_episodes(baselines()[name], seeds))["mean_profit"], name


def test_llm_vote_reward():
    from scripts.train_grpo_llm import UNPARSEABLE, build_rows, vote_reward

    def reply(text):
        return [{"role": "assistant", "content": text}]

    rewards = vote_reward(
        [reply("DECISION: APPROVE"), reply("DECISION: APPROVE"), reply("DECISION: REJECT"), reply("hmm")],
        approve_value=[0.2, -0.7, -0.7, 0.2],
    )
    assert rewards == [0.2, -0.7, 0.0, UNPARSEABLE]
    for head in ("risk", "fraud", "policy"):
        assert "DECISION" in build_rows(head, 1, 0)[0]["prompt"][0]["content"]
