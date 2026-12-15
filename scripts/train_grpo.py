"""
Train the council weight network with GRPO and save the best checkpoint.

  python scripts/train_grpo.py                 # about 3 minutes on a laptop CPU
  python scripts/train_grpo.py --iterations 5 --out /tmp/net.json --curve /tmp/c.csv

The checkpoint is picked on validation seeds. Test seeds are only touched by
scripts/evaluate.py.
"""

import argparse
import copy
import csv
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.dynamic_weight_net import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DynamicWeightDecisionEngine,
    save_weight_net,
)
from brain.evaluation import VALIDATION_SEEDS, engine_policy, run_episodes, summarize  # noqa: E402
from brain.grpo_trainer import GRPOConfig, GRPOTrainer  # noqa: E402


def main() -> None:
    defaults = GRPOConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, value in asdict(defaults).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--out", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--curve", default=str(ROOT / "results" / "training_curve.csv"))
    args = ap.parse_args()

    config = GRPOConfig(**{k: getattr(args, k) for k in asdict(defaults)})
    trainer = GRPOTrainer(config)
    rows, best = [], {"profit": float("-inf"), "state": None, "iteration": 0}

    def validate(iteration: int, metrics: dict) -> None:
        engine = DynamicWeightDecisionEngine(trainer.net)
        summary = summarize(run_episodes(engine_policy(engine), VALIDATION_SEEDS))
        rows.append(dict(iteration=iteration, validation_profit=summary["mean_profit"],
                         validation_ci95=summary["ci95"], **metrics))
        if summary["mean_profit"] > best["profit"]:
            best.update(profit=summary["mean_profit"], iteration=iteration,
                        state=copy.deepcopy(trainer.net.state_dict()))
        print(f"iter {iteration:4d}  validation profit {summary['mean_profit']:>10,.0f} "
              f"+/- {summary['ci95']:,.0f}", flush=True)

    validate(0, {})

    def on_iteration(i: int, metrics: dict) -> None:
        if i % args.eval_every == 0 or i == config.iterations:
            validate(i, metrics)

    trainer.train(on_iteration)
    trainer.net.load_state_dict(best["state"])
    save_weight_net(trainer.net, args.out, {
        "algorithm": "GRPO", "config": asdict(config), "iteration": best["iteration"],
        "validation_profit": round(best["profit"], 2),
    })

    Path(args.curve).parent.mkdir(parents=True, exist_ok=True)
    with open(args.curve, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[-1]), restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved iteration {best['iteration']} to {args.out}")


if __name__ == "__main__":
    main()
