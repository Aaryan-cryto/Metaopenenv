"""
GRPO for a council head's LLM, using TRL and the applicant simulator.

The reward is computed live from each completion: parse the vote, then score it
with the simulator's hidden default probability. Run one head at a time on a GPU.

  uv sync --extra train
  python scripts/train_grpo_llm.py --head risk --base-model Keva1ya/qwen-risk-merged

This trains the heads. scripts/train_grpo.py trains the network that weighs them.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.council.llm import parse_vote  # noqa: E402
from env.action import LoanAction  # noqa: E402
from env.data_generator import SyntheticDataGenerator  # noqa: E402
from env.loan_env import LoanApprovalEnv  # noqa: E402

INFO_VALUE = -0.01       # small price for asking, as in the portfolio task
UNPARSEABLE = -1.0       # as bad as losing the whole loan


def build_rows(head: str, n: int, seed: int) -> list:
    env = LoanApprovalEnv("hard", use_llm=False, log_dissent=False)
    generator = SyntheticDataGenerator(seed)
    rows = []
    for _ in range(n):
        applicant = generator.generate()
        reports = [agent.analyze(applicant.obs) for agent in env.desks[head]]
        prompt = env.heads[head].build_prompt(applicant.obs, reports)
        rows.append({
            "prompt": [{"role": "user", "content": prompt}],
            # Expected profit of approving, as a fraction of the loan.
            "approve_value": applicant.expected_pnl / applicant.obs.loan_amount,
        })
    return rows


def vote_reward(completions, approve_value, **_) -> list:
    """TRL reward function. Declining is worth 0, so approving must beat that."""
    rewards = []
    for completion, value in zip(completions, approve_value):
        try:
            decision, _, _ = parse_vote(completion[0]["content"])
        except ValueError:
            rewards.append(UNPARSEABLE)
            continue
        rewards.append({
            LoanAction.APPROVE: value,
            LoanAction.REJECT: 0.0,
            LoanAction.REQUEST_MORE_INFO: INFO_VALUE,
        }[decision])
    return rewards


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True, choices=("risk", "fraud", "policy"))
    ap.add_argument("--base-model", required=True, help="Hub id or local path")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--applicants", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8, help="must be a multiple of --num-generations")
    ap.add_argument("--num-generations", type=int, default=8, help="GRPO group size")
    ap.add_argument("--max-completion-length", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.02, help="KL weight to the base model")
    ap.add_argument("--no-lora", action="store_true", help="train all weights")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    peft_config = None
    if not args.no_lora:
        from peft import LoraConfig
        peft_config = LoraConfig(
            r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"
        )

    output_dir = args.output_dir or f"checkpoints/{args.head}-grpo"
    trainer = GRPOTrainer(
        model=args.base_model,
        reward_funcs=vote_reward,
        train_dataset=Dataset.from_list(build_rows(args.head, args.applicants, args.seed)),
        peft_config=peft_config,
        args=GRPOConfig(
            output_dir=output_dir,
            max_steps=args.steps,
            learning_rate=args.lr,
            beta=args.beta,
            num_generations=args.num_generations,
            per_device_train_batch_size=args.batch_size,
            max_completion_length=args.max_completion_length,
            logging_steps=10,
            save_steps=max(args.steps // 4, 1),
            report_to="none",
            seed=args.seed,
        ),
    )
    trainer.train()
    trainer.save_model(output_dir)
    print(f"saved {args.head} head to {output_dir}")


if __name__ == "__main__":
    main()
