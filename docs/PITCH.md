# Sententia: the pitch

All numbers come from our simulator: profit on 500 held-out episodes of 24 applicants, dissent and fairness on 20,000 separate applicants. Say so out loud; it is the first thing a lender will ask.

## One line

Sententia is an AI credit committee that learns whose judgement to trust, and proves which of its approvals are safe to automate.

## 30 seconds

Most automated lending gives you one model and one score. When it is wrong, nobody argued. Sententia works like a credit committee: a Risk head, a Fraud head and a Policy head each vote with reasons. Then reinforcement learning does what a good chair does, and works out whose vote should carry this decision. In simulation, our hackathon engine lost 28,000 per 24-applicant queue. The trained one makes 115,000, with defaults down from 17.8% to 12.4% and fraud in the book cut by more than half. Before an approval is automated, a certificate checks that loans like it default at most 10% of the time. And every decision comes with a receipt: why, who tipped it, and what would change it.

## Four-minute script

**The loan (30 s).** It is 11:42 at night. An application lands: credit score 718, eight years in the same job. It looks clean. But the application contradicts itself, spending is erratic, identity checks are pending, and the loan is more than five times income. One score averages those warnings away.

**The committee (40 s).** In Sententia, nine specialist checks feed three heads. On this loan, Risk says approve. Policy says approve. Fraud says reject. A majority vote funds it. So the real question is not "what does the committee think?" It is "who should we listen to right now?"

**The learning (50 s).** We built that as a reinforcement learning problem on Meta's OpenEnv. An episode is a queue of 24 applicants and a fixed pot of capital. Fund a loan and the money is locked. Ask for documents and you pay for them. Defaults and fraud are hidden until it is too late. We train a small network with GRPO: eight copies of the lender face the same applicants, and each choice is judged against its siblings. The network never invents a decision. It only sets how loud each head speaks.

**The result (40 s).** On applicants it had never seen, the hackathon engine loses 28,000 per queue. The best fixed weights we could find make 64,000. The trained engine makes 115,000. Three training runs agree to within 5,000. It learned to listen mostly to Fraud, and to bring in Risk when that pays. When it sided with a lone dissenter against the majority, it refused loans that would have lost 87,000 each on average.

**The hard part (45 s).** Here is the hard problem. Our committee approves loans the old rule turned down. The old book has no outcomes for those. So how do you know it is safe before you lend? Our answer: while the book is collected, draw one desk at random and follow its vote. Our engine can only pick an outcome some desk voted for, so every loan it wants had a known chance of being in that book. That turns disagreement into evidence. In 500 simulated trials our certificate kept its promise 98% of the time and automated 79% of approvals. Trusting the old book broke the promise in 14% of trials. The loans we hold back for a person default at 32%.

**The receipt (20 s).** Every decision explains itself. Why: the findings behind it. Who tipped it: we silence each desk and decide again. What would change it: the smallest change that gets an approval. Nobody asks a model to make up an explanation; we re-run the decision. And if the file looks like fraud, we give reasons but no coaching.

**The guardrails (20 s).** Some things are not up for a vote. Failed identity checks are always a no, for the model and for the operator. Written lending policy is a no unless a person overrides it, and that override is logged.

**The ask (10 s).** We have the environment, the training and the product. We want a lender with historical outcomes, so the next number we show you is not simulated.

## Demo (two minutes)

1. `uv run python app.py`, open `http://localhost:7860`.
2. The 11:42 loan is already in the form. Click **Analyze**. Point at the two approvals, the dissent, the final `REJECT`, and the receipt line "Without the Fraud desk: APPROVE".
3. Set **Fraud Desk** emphasis to 0 and analyze again. The answer flips to `APPROVE`. That is what ignoring the dissenter costs.
4. Put emphasis back, set KYC to `FAILED`, select `APPROVE`. It still rejects.
5. Make it an honest loan with one problem: KYC `VERIFIED`, action Auto, loan 200,000, consistency 0.9, volatility 0.3, term 30. The receipt names the broken rule and the fix: a 25-year term.
6. Show the dissent table in the README and `results/evaluation.png`.

## Why it is different

| | Single score | Plain multi-agent vote | Sententia |
|---|---|---|---|
| Shows disagreement | No | Yes | Yes, logged with reasons |
| Adapts who it trusts | No | No | Learned per applicant and portfolio |
| Knows what dissent is worth | No | No | Measured per loan in simulation |
| Proves automation is safe before lending | No | No | Certificate from its own randomized votes |
| Explains by re-running the decision | Rarely | Rarely | Reasons, pivots and recourse |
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

**What about bias?** We audited age in simulation and publish the bad result. Among creditworthy applicants, the least approved age band gets 0.47 of the rate of the most approved one, well below the 0.80 rule of thumb. The cause is the written age policy, not the learned weights: inside policy the ratio is 0.98. A lender needs its own fair-lending review before real use.

**Is it novel?** The parts are known: agent committees, off-policy weighting, Learn then Test, betting bounds. The closest papers either calibrate where every answer is known, or pay for separate random audits. We have not found one that certifies a learning committee from its own randomized votes. Our review was short, so we say "we have not found", not "first". See docs/RESEARCH.md.

**Did anything fail?** Yes. We expected disagreement itself to show which approvals are risky. Alone it automates only 20% of approvals, and adding votes to the risk score changed nothing. Dissent helps us collect evidence and choose the decision, not grade the risk afterwards.

**Is drawing a desk at random fair to applicants?** Two similar applicants can get different answers while the book is collected. That needs legal and ethical sign-off. It only happens where the desks disagree, and firm rules still apply.

## Roadmap

1. GRPO run for the Risk and Fraud LLM heads, then retrain the weights on their votes.
2. Refit the simulator to one lender's historical outcomes.
3. A lender's own fair-lending review, starting with the age rules.
4. Shadow-mode pilot, then a certificate from the lender's own outcomes.
