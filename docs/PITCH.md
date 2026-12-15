# Sententia: the pitch

All performance numbers come from our simulator, on 500 held-out episodes of 24 applicants. Say so out loud; it is the first thing a lender will ask.

## One line

Sententia is an AI credit committee that learns whose judgement to trust.

## 30 seconds

Most automated lending gives you one model and one score. When it is wrong, nobody argued. Sententia works like a credit committee: a Risk head, a Fraud head and a Policy head each vote with reasons. Then reinforcement learning does what a good chair does, and works out whose vote should carry this decision. In simulation, our hackathon engine lost 28,000 per 24-applicant queue. The trained one makes 115,000, with defaults down from 17.8% to 12.4% and fraud in the book cut by more than half. Every decision still names the head that argued for it.

## Three-minute script

**The loan (30 s).** It is 11:42 at night. An application lands: credit score 718, eight years in the same job. It looks clean. But the application contradicts itself, spending is erratic, identity checks are pending, and the loan is more than five times income. One score averages those warnings away.

**The committee (40 s).** In Sententia, nine specialist checks feed three heads. On this loan, Risk says approve. Policy says approve. Fraud says reject. A majority vote funds it. So the real question is not "what does the committee think?" It is "who should we listen to right now?"

**The learning (50 s).** We built that as a reinforcement learning problem on Meta's OpenEnv. An episode is a queue of 24 applicants and a fixed pot of capital. Fund a loan and the money is locked. Ask for documents and you pay for them. Defaults and fraud are hidden until it is too late. We train a small network with GRPO: eight copies of the lender face the same applicants, and each choice is judged against its siblings. The network never invents a decision. It only sets how loud each head speaks.

**The result (40 s).** On applicants it had never seen, the hackathon engine loses 28,000 per queue. The best fixed weights we could find make 64,000. The trained engine makes 115,000. Three training runs agree to within 5,000. It learned to listen mostly to Fraud, and to bring in Risk when that pays.

**The guardrails (20 s).** Some things are not up for a vote. Failed identity checks are always a no, for the model and for the operator. Written lending policy is a no unless a person overrides it, and that override is logged.

**The ask (10 s).** We have the environment, the training and the product. We want a lender with historical outcomes, so the next number we show you is not simulated.

## Demo (two minutes)

1. `uv run python app.py`, open `http://localhost:7860`.
2. Enter the 11:42 loan (values in the README's `/decide` example). Click **Analyze**. Point at the two approvals, the dissent and the final `REJECT`.
3. Set **Fraud Desk** emphasis to 0 and analyze again. The answer flips to `APPROVE`. That is what ignoring the dissenter costs.
4. Put emphasis back, set KYC to `FAILED`, select `APPROVE`. It still rejects.
5. Show `results/training_curve.png` and `results/evaluation.png`.

## Why it is different

| | Single score | Plain multi-agent vote | Sententia |
|---|---|---|---|
| Shows disagreement | No | Yes | Yes, logged with reasons |
| Adapts who it trusts | No | No | Learned per applicant and portfolio |
| Knows capital is finite | Rarely | No | Yes, it is in the state |
| Rules a model cannot outvote | Varies | Rarely | KYC and written policy |
| Open training environment | No | No | OpenEnv, seeded, reproducible |

## Who it is for

- **First customers:** mid-size digital lenders that already have outcome data and a manual review queue.
- **How it starts:** shadow mode. Sententia scores the same applications as the current process and funds nothing. Compare after outcomes arrive.
- **How it earns:** a fee per decision, plus a setup fee to retrain on the lender's own outcomes. Pricing is untested.
- **Second audience:** RL researchers who want a seeded, economically grounded OpenEnv task.

## Hard questions

**Is this real data?** No. The simulator has hidden truth and noisy signals, and its rates are our assumptions. What we have shown is that the method finds value the council leaves on the table. The size of the gain on a real book is unknown.

**Did you just learn your own rules back?** No. The reward is profit, and the hidden default model is different from the hand-written rubric. Following that rubric makes 34,000; the trained engine makes 115,000.

**Why not let the network decide directly?** It might earn more. We chose a policy that can only pick between positions a head defended, because a lender has to explain each decision.

**It mostly trusts Fraud. Why keep three heads?** Fraud alone makes 32,000. Knowing when to listen to Risk is worth another 82,000. The Policy head's vote added nothing, so we turned its core rules into a veto. The training told us that.

**Are the LLM heads trained with RL?** Not yet. The TRL training script runs end to end, but nobody has done the GPU run. The results here use the rule-based heads.

**What about bias?** Not tested yet. It needs a fair-lending review before any real use, and we would do that in shadow mode.

## Roadmap

1. GRPO run for the Risk and Fraud LLM heads, then retrain the weights on their votes.
2. Refit the simulator to one lender's historical outcomes.
3. Fair-lending tests and adverse-action reasons.
4. Shadow-mode pilot.
