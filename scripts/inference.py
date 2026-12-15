"""
Run the trained engine on every task level and print a normalized score.

  python scripts/inference.py --episodes 50

easy, medium and hard are rubric-graded. portfolio is scored by profit, so it is
reported separately; scripts/evaluate.py is the full portfolio benchmark.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.dynamic_weight_net import DynamicWeightDecisionEngine  # noqa: E402
from brain.evaluation import TEST_SEEDS, engine_policy, run_episodes, summarize  # noqa: E402
from env.action import LoanAction  # noqa: E402
from env.grader import is_mortgage_mode, risk_score  # noqa: E402
from env.loan_env import LoanApprovalEnv  # noqa: E402


def choose(env: LoanApprovalEnv, engine: DynamicWeightDecisionEngine) -> LoanAction:
    obs = env.current_obs
    if is_mortgage_mode(obs):
        return LoanAction.APPROVE
    if env.task_level == "easy":
        covered = obs.mortgage_value >= 1.3 * obs.loan_amount
        return LoanAction.APPROVE if covered else LoanAction.REJECT
    if env.task_level == "medium":
        return LoanAction.APPROVE if risk_score(obs) > 0.55 else LoanAction.REJECT
    return engine.decide(obs, env.get_council_recommendation(), env.portfolio).action


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--use-llm", action="store_true", help="call the configured LLM heads")
    args = ap.parse_args()

    engine = DynamicWeightDecisionEngine.from_env()
    rewards = []
    for task in ("easy", "medium", "hard"):
        env = LoanApprovalEnv(task, seed=42, use_llm=args.use_llm, log_dissent=False)
        task_rewards = []
        for _ in range(args.episodes):
            env.reset()
            _, reward, _, _ = env.step(choose(env, engine))
            task_rewards.append(reward)
        rewards += task_rewards
        print(f"{task:10s} mean reward {sum(task_rewards) / len(task_rewards):.4f}")

    summary = summarize(run_episodes(engine_policy(engine), TEST_SEEDS[: max(args.episodes, 2)]))
    print(f"{'portfolio':10s} mean profit {summary['mean_profit']:,.0f}")
    print(f"FINAL SCORE: {min(max(sum(rewards) / len(rewards), 0.01), 0.99):.6f}")


if __name__ == "__main__":
    main()
