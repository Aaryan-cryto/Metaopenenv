"""
Compare the trained engine with every baseline on held-out test seeds.

  python scripts/evaluate.py                     # 500 episodes per policy
  python scripts/evaluate.py --checkpoint a.json b.json   # several training runs

Writes results/evaluation.json and, if matplotlib is installed, results/*.png.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.dynamic_weight_net import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DynamicWeightDecisionEngine,
    load_weight_net,
)
from brain.evaluation import (  # noqa: E402
    TEST_SEEDS,
    VALIDATION_SEEDS,
    baselines,
    engine_policy,
    run_episodes,
    static_weight_policy,
    summarize,
)


def best_static_weights() -> tuple:
    """Grid search on validation seeds: (profit, weights) of the best fixed council."""
    grid = [(a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11 - a)]
    return max(
        (summarize(run_episodes(static_weight_policy(w), VALIDATION_SEEDS))["mean_profit"], w)
        for w in grid
    )


def plot(summaries: dict, static_profit: float, curve_path: Path, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return

    names = sorted(summaries, key=lambda n: summaries[n]["mean_profit"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(
        names, [summaries[n]["mean_profit"] / 1000 for n in names],
        xerr=[summaries[n]["ci95"] / 1000 for n in names],
        color=["#1f6f8b" if n == "grpo" else "#b8c4cc" for n in names],
        error_kw=dict(ecolor="#4a4a4a", lw=1, capsize=2),
    )
    ax.axvline(0, color="#4a4a4a", lw=0.8)
    ax.set_xlabel("Mean simulated profit per 24-applicant episode (thousands, 95% CI)")
    ax.set_title("Held-out test seeds", loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "evaluation.png", dpi=150)

    if curve_path.exists():
        data = np.genfromtxt(curve_path, delimiter=",", names=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        y, ci = data["validation_profit"] / 1000, data["validation_ci95"] / 1000
        ax.plot(data["iteration"], y, color="#1f6f8b", lw=2)
        ax.fill_between(data["iteration"], y - ci, y + ci, color="#1f6f8b", alpha=0.15, lw=0)
        ax.axhline(static_profit / 1000, color="#8a5a00", ls="--", lw=1)
        ax.text(data["iteration"][-1], static_profit / 1000, "best fixed weights", ha="right", va="bottom", color="#8a5a00")
        ax.set_xlabel("GRPO iteration")
        ax.set_ylabel("Validation profit (thousands)")
        ax.set_title("GRPO training", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out_dir / "training_curve.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", nargs="+", default=[DEFAULT_CHECKPOINT],
                    help="first is reported as 'grpo', the rest as 'grpo_run2', ...")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    static_profit, static = best_static_weights()
    policies = baselines()
    policies["best_static_weights"] = static_weight_policy(static)
    for i, path in enumerate(args.checkpoint, start=1):
        engine = DynamicWeightDecisionEngine(load_weight_net(path))
        policies["grpo" if i == 1 else f"grpo_run{i}"] = engine_policy(engine)

    runs = {name: run_episodes(policy, TEST_SEEDS) for name, policy in policies.items()}
    summaries = {name: summarize(r) for name, r in runs.items()}

    # Every policy faces the same applicants, so compare episode by episode.
    ours = np.array([r["profit"] for r in runs["grpo"]])
    for name, r in runs.items():
        diff = ours - np.array([x["profit"] for x in r])
        summaries[name]["grpo_advantage"] = float(diff.mean())
        summaries[name]["grpo_advantage_ci95"] = float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff)))

    print(f"{'policy':22s}{'profit':>11s}{'95% CI':>10s}{'default':>9s}{'fraud':>8s}{'approve':>9s}{'GRPO lead':>20s}")
    for name in sorted(summaries, key=lambda n: -summaries[n]["mean_profit"]):
        s = summaries[name]
        print(f"{name:22s}{s['mean_profit']:>11,.0f}{s['ci95']:>10,.0f}{s['default_rate']:>9.1%}"
              f"{s['fraud_share_of_book']:>8.1%}{s['approvals_per_episode']:>9.1f}"
              f"{s['grpo_advantage']:>12,.0f} ±{s['grpo_advantage_ci95']:,.0f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "evaluation.json", "w") as f:
        json.dump({"test_seeds": [TEST_SEEDS.start, TEST_SEEDS.stop],
                   "best_static_weights": static, "policies": summaries}, f, indent=2)
    plot(summaries, static_profit, args.out_dir / "training_curve.csv", args.out_dir)


if __name__ == "__main__":
    main()
