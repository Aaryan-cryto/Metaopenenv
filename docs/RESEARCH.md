# Literature review, research gap and method

December 2026. This is a focused review, not a systematic one: nine web searches and eight arXiv queries. Papers marked † were read beyond the abstract by searching their full text for overlap with our method. Papers marked ‡ were seen only in search summaries. All others were read at abstract level. Check the originals before citing.

## 1. What has been done

### Committees of agents for credit
- [MASCA](https://arxiv.org/abs/2507.22758) (2025) layers LLM agents that mirror a credit assessment process.
- [Structured debate](https://arxiv.org/abs/2510.17108) (2025) has two sides argue over corporate credit evidence. Professionals rated its reports above a single agent's.
- [CreditXAI](https://arxiv.org/abs/2510.22222) (2025) simulates credit analysts working together on corporate ratings.
- [CreditAgent, "Learning to Fuse"](https://www.preprints.org/manuscript/202605.0599) (2026) ‡ studies how specialist opinions should be fused, with the other parts held fixed, on 6,000 real credit cases. It is the closest work on fusing agents for credit.
- [FinCom](https://arxiv.org/abs/2606.00939) (2026) makes financial agents critique or commit, to stop them agreeing too easily.

### Learning who decides
- [Learning to defer](https://arxiv.org/abs/1711.06664) (Madras et al., 2017) and its [consistent estimators](https://arxiv.org/abs/2006.01862) (Mozannar and Sontag, 2020) train a model to pass cases to an expert.
- [Online learning to defer with varying experts](https://arxiv.org/abs/2605.12340) (2026) handles feedback seen only for the chosen expert.
- [GRPO](https://arxiv.org/abs/2402.03300) (Shao et al., 2024) is the training method behind our desk weights.

### When agents should stop and ask a person
- [Conformal Social Choice](https://arxiv.org/abs/2604.07667) (2026) † turns multi-agent debate into act-or-escalate decisions with a coverage guarantee. It calibrates on questions whose right answer is known.
- [DiscoUQ](https://arxiv.org/abs/2603.20975) (2026) reads uncertainty from the structure of disagreement.
- [Act or Escalate?](https://arxiv.org/abs/2604.08588) (2026) measures when language models escalate, with loan approval among its five domains.

### Finite-sample guarantees
- [Risk-controlling prediction sets](https://arxiv.org/abs/2101.02703) (2021), [Learn then Test](https://arxiv.org/abs/2110.01052) (2021) and [conformal risk control](https://arxiv.org/abs/2208.02814) (2022) bound the risk of a tuned rule.
- [Pareto testing](https://arxiv.org/abs/2210.07913) (2022) spends part of the data on ordering the tests.
- [Betting confidence bounds](https://arxiv.org/abs/2010.09686) (Waudby-Smith and Ramdas, 2020) give tight, anytime-valid tests for bounded means.
- [Selective conformal risk control](https://arxiv.org/abs/2512.12844) (2025) and a [joint certificate](https://arxiv.org/abs/2606.08517) (2026) add abstention.

### Outcomes seen only for funded loans
- [The selective labels problem](https://www.cs.cornell.edu/home/kleinber/kdd17-selective.pdf) (Lakkaraju et al., 2017) names the issue: past decisions choose which outcomes exist.
- [Learning from multiple decision-makers](https://arxiv.org/abs/2306.07566) (Chen, Li and Mao, 2023) uses the fact that different people decided different cases to correct for it.
- [Fair decisions despite imperfect predictions](https://arxiv.org/abs/1902.02979) (Kilbertus et al., 2019) argues for exploring policies in lending.
- [PLOT](https://arxiv.org/abs/2112.02185) (2021) and [RL for underwriting](https://arxiv.org/abs/2212.07632) (2022) treat lending as a bandit problem.
- [The illusion of improvement](https://arxiv.org/abs/2606.18479) (2026) shows how reject inference can look better while it gets worse, and proposes controlled exploration.
- [Freshness-constrained audit capacity](https://arxiv.org/abs/2608.08577) (2026) † authorizes fraud automation with finite-sample control from separate randomized audits. It is the closest work on certifying automation under selective labels. Its full text does not mention committees, importance weights or multiple agents.

## 2. The gap

| Work | Committee of agents | Learned who to trust | Works when only funded loans have outcomes | Finite-sample guarantee | Sends cases to a person |
|---|:-:|:-:|:-:|:-:|:-:|
| MASCA, structured debate, CreditXAI | yes | – | – | – | – |
| CreditAgent ‡ | yes | yes | not stated | not stated | not stated |
| Conformal Social Choice | yes | – | – | yes | yes |
| Online learning to defer | experts | yes | chosen expert only | no risk limit stated | yes |
| Selective conformal risk control | – | – | – | yes | abstains |
| Audit capacity for fraud | – | – | yes, by separate audits | yes | yes |
| **Sententia** | **yes** | **yes** | **yes, by the committee itself** | **yes** | **yes** |

A dash means the abstract does not claim it.

**The gap we work in:** a committee of agents that learns whom to trust changes which loans get approved. The lender's old book says nothing about the loans the old rule turned down. So before the new committee lends anything, nobody can say how often its approvals will default. Agent papers skip this because their test questions have known answers. Risk-control papers for selective labels pay for separate random audits.

**Our idea:** a committee already contains the randomness needed. Let chance pick which desk decides while the book is collected, and the desks' own disagreements become a small experiment.

We have not found this combination in published work. The parts are all known, and this review is too short to prove nobody has done it.

## 3. Method

### 3.1 Rotating chair
For each application, draw one desk at random and follow its vote. Desk *i* is drawn with probability

```
q_i = 0.7 * confidence_i / (sum of confidences) + 0.3 / 3
```

The chance that action *a* was taken is known exactly: `pi(a | x) = sum of q_i over desks that voted a`.

**Support.** The trained engine can only pick an outcome that some desk voted for. So for every approval it makes, `pi(approve | x) >= 0.3 / 3 = 0.1`. Every loan the new engine wants had a known chance of being in the old book. In the simulator that chance is never below about one in three; approvals under one in five would go to a person. No loan is ever funded that all three desks refused.

### 3.2 Certificate
Let `A_t` be the rule "the engine approves and the risk score is at most *t*". The risk score is a logistic model of default, fitted on funded loans in one part of the book. On another part, compute for each applicant in `A_t`

```
Z = funded / pi(approve | x) * (defaulted - alpha)
```

Unfunded applicants give `Z = 0`, so their missing outcomes are never needed. Because the draw of the chair does not depend on the outcome,

```
E[Z] = P(A_t) * (default rate of A_t - alpha)
```

So `E[Z] <= 0` exactly when the rule keeps its promise.

**Test.** Bet against `E[Z] >= 0`. Start with wealth 1 and multiply by `1 - b * Z` for each applicant, where the stake `b` depends only on earlier applicants and can never lose everything. If the promise is false, the expected wealth never grows, and by Ville's inequality it reaches `1 / delta` with probability at most `delta`. If wealth gets there, certify *t*.

**Choosing t.** Candidates are ordered on a third part of the book and tested in that order until the first failure. A false certificate needs the first false candidate to pass, so the chance of any false certificate is still at most `delta`.

**What is promised.** With probability at least 90% over the draw of the book, at most 10% of the automated approvals default. Everything else the engine approves goes to a person.

**What must hold.** Live applicants come from the same population as the book. Outcomes have matured. The chair's probabilities were recorded correctly. The engine was fixed before certification; the certificate stores the engine's fingerprint and is refused if the weights change. It covers first-look approvals by the engine on neutral settings with rule-based votes.

### 3.3 Monitor
The same bet, turned around, runs on live loans. It raises an alarm when their default rate is no longer believable as 10% or less.

## 4. Results

All in simulation, where the true default rate of every certified rule is known. Each row is 500 simulated books of 25,000 applicants, with a 10% default limit and 90% confidence. A promise is broken when the true default rate of the certified rule is above 10%. At most 10% of trials may break it.

![Broken promises and automation by design](../results/certificate.png)

| How the book was collected and used | Broken promises | Approvals automated | True default rate |
|---|---:|---:|---:|
| **Rotating chair, weighted (ours)** | **2.0%** | **79.3%** | **8.3%** |
| Rotating chair, weights ignored | 4.8% | 82.8% | 8.9% |
| Old majority rule, treated as if complete | **13.8%** | 85.7% | 9.2% |
| Old majority rule plus 10% random audits, weighted | 1.2% | 55.6% | 6.6% |
| Every outcome known (not possible in practice) | 1.0% | 82.4% | 8.6% |

- **The old book breaks its promise.** It never contains 15.5% of the loans the new engine approves, and those default at 18.4%.
- **The chair comes close to knowing everything.** It automates 79.3% of approvals against 82.4% with every outcome known.
- **Random audits are valid but weaker.** They automate 55.6% at the same book size.
- **Collecting with the chair did not cost extra here.** First-look profit per applicant is -4,605 with the chair, -7,084 with the old majority rule and -7,658 with audits. All three lose money; the chair loses least because the majority rule is poor.
- **What is held back deserves a look.** In the shipped certificate the automated approvals default at 9.3% and the ones sent to a person at 32.3%. That is 48 reviews per 1,000 applicants.

**Book size matters.** With 5,000 applicants nothing could be certified in 87% of trials, and with 10,000 in 35%. A small lender gets a "not enough evidence" answer.

**Monitoring.** If nothing changes, the monitor raises a false alarm in under 2% of runs of 2,000 loans. In a simulated recession, where the true rate jumps to 18.5%, it always alarms, after a median of 111 loans. If fraud doubles, the risk score absorbs most of it: the rate only rises to 10.5%, and the monitor alarms in 10% of runs.

## 5. What did not work

- **Disagreement is a poor risk score.** We expected the number of dissenting desks to tell us which approvals to hold back. Used alone it automates 19.8% of approvals, and learned trust 26.6%, against 79.3% for the full score.
- **The votes add nothing to the risk score.** A score that sees only the application does just as well (79.2%). In this project dissent is valuable for collecting evidence and for choosing the decision, not for grading risk afterwards.
- **Ignoring the weights was good enough here.** It broke 4.8% of promises, inside the limit. The weights are what make the guarantee hold in general; our simulator does not show a large difference.

## 6. Limits

- One simulator, written by us, with no real loan data. Nothing here shows the size of the effect at a real lender.
- The guarantee is for the whole group of automated approvals, not for each applicant or each age group.
- It limits how many loans default, not how much money is lost.
- Choosing a desk at random means two similar applicants can get different answers while the book is collected. A lender needs legal and ethical approval for that.
- If staff can see information the desks do not record, and act on it, the weights are wrong.

## 7. Next

1. Repeat on public loan data with outcomes, where rejected applicants must still be simulated.
2. Certify money lost instead of loans defaulted.
3. Guarantees per age group.
4. Compare with CreditAgent's learned fusion on its public dataset.
