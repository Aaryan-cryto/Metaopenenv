# The Sententia model, explained

Read this first if you are new to the project. No background in machine learning is needed for the first two sections.

## In one paragraph

Sententia decides loan applications the way a credit committee does. Three desks look at the same application and vote. A small trained network decides how much each desk should count for this loan. Firm rules can stop a loan whatever the votes say. Before an approval is automated, a statistical certificate checks that loans like it default no more often than a set limit; if not, a person decides. Every decision comes with a receipt that says why, who tipped it and what would change it.

```mermaid
flowchart LR
    A["Application<br/>19 fields"] --> B["Nine checks"]
    B --> C["Three desks vote"]
    C --> D{"Rule broken?"}
    D -- yes --> X["REJECT"]
    D -- no --> E["Learned weights<br/>pick a desk's outcome"]
    E --> F["REJECT or<br/>ask for documents"]
    E --> G["APPROVE"]
    G --> H{"Covered by the<br/>certificate?"}
    H -- yes --> I["Automate"]
    H -- no --> J["A person decides"]
```

## Two loans, start to finish

**Loan 1: the desks disagree, and the dissenter wins.** Credit score 718, eight years in one job, asking for 480,000 on an income of 90,000. The Risk desk and the Policy desk approve. The Fraud desk rejects: spending is erratic, the application contradicts itself and the identity check is pending. The network gives the Fraud desk almost all the weight. Outcome: `REJECT`. The receipt says that without the Fraud desk the loan would have been approved. It offers no tips for getting approved, because the fraud signals are strong.

**Loan 2: approved, but not automated.** Credit score 573, two years employed, asking for 268,262 against a property worth 291,780. The Fraud desk approves; Risk and Policy want more information. The network sides with Fraud: `APPROVE`. The certificate then looks at the risk score, which puts the chance of default at about 24%. The certified limit for a single loan is about 23%. Outcome: a person decides. In the simulator the true chance was 22%.

## The parts

### 1. Nine checks and three desks
Each desk runs three rule-based checks and turns them into one vote (`APPROVE`, `REJECT` or `REQUEST_MORE_INFO`) with a confidence and reasons.

| Desk | Checks |
|---|---|
| Risk | credit history, income, debt |
| Fraud | spending patterns, consistency, bank KYC |
| Policy | compliance, loan term, collateral |

A desk can use a language model if you supply one. If the model fails or gives no clear decision, the desk uses its rules for that vote.

### 2. Firm rules
Failed bank KYC is always a reject, and nobody can override it. A breach of written policy (age 21 to 60, repaid by 70, at most 25 years) is a reject unless a person grants an exception. Loans with collateral worth 1.3 times the amount are approved without a vote, as long as there is no strong fraud signal or policy breach.

### 3. Learned weights
A network with two hidden layers reads 31 numbers about the applicant, the votes and the portfolio, plus the three confidences. It outputs three weights that add up to 1. Each desk puts its weight behind its vote, and the heaviest outcome wins.

The network can only choose an outcome that a desk argued for. That keeps decisions explainable, and it is also what makes the certificate possible.

It was trained with GRPO, a reinforcement learning method. Eight copies of a lender face the same 24 applicants with the same pot of money. Each choice is scored by how much more or less it earned than the same choice point did for the other copies.

### 4. Certificate
The trained network is new, so it has no track record. An old lender's book does not help directly, because it only shows what happened to loans the old rule funded.

Sententia solves this while the book is being collected. For each application, one desk is drawn at random, with known chances, and its vote is followed. Since the network can only pick an outcome some desk voted for, every loan it would approve had a real chance of being in the book. Loans that were unlikely to be in the book count for more, which corrects the picture.

A betting test then asks whether the evidence is strong enough to say "at most 10% of these loans default". It only says yes when a gambler betting against that claim's opposite would have multiplied their money by ten. The result is a limit on the risk score. Approvals under the limit are automated; the rest go to a person.

The formulas and proof sketch are in [RESEARCH.md](RESEARCH.md#3-method).

### 5. Receipt
The receipt is found by running the decision again, not by asking a model to explain itself.

- **Why:** the checks behind the outcome.
- **Who tipped it:** silence each desk in turn and see whether the outcome changes.
- **What would change it:** the smallest single change to the loan amount, term, debt or collateral that gets an approval.

### 6. Monitor
Once loans are live, the same betting idea watches repayments and raises an alarm if defaults stop fitting the promise. It is a class in the code (`RiskMonitor`); you need to connect it to your repayment data.

## What each part is worth, in the simulator

| Part | Evidence |
|---|---|
| Learned weights | 114,910 profit per 24 applicants, against 64,132 for the best fixed weights and -27,821 for confidence weighting |
| Siding with the dissenter | Loans refused against the majority would have lost 86,582 each on average |
| Certificate | Keeps its promise in 98% of 500 trials and automates 79% of approvals. Using the old majority book instead breaks the promise in 13.8% |
| Age check | Learned weights treat age bands almost alike (0.98). The written age rules do not (0.47) |

## What it cannot do

- It has never seen a real loan. All evidence comes from our own simulator.
- The certificate in this repository was issued on a simulated book. A lender must issue its own.
- The certificate limits how many automated loans default as a group. It says nothing about one applicant, one age group or the amount of money lost.
- It covers first-look approvals with rule-based votes and neutral settings. Other council approvals go to a person. Collateral auto-approvals skip the council and are not covered.
- It is not legal advice, and receipts are not reviewed adverse-action notices.

## Words used here

| Word | Meaning |
|---|---|
| Book | The record of past loans and how they ended |
| Dissent | A desk voting against the other two |
| Propensity | The known chance that a loan was funded while the book was collected |
| Certificate | A limit on the risk score, with a promise about defaults below it |
| Broken promise | A certificate whose loans really default more often than it says |
| Selective labels | Only funded loans ever show an outcome |

## Where it lives in the code

| Part | File |
|---|---|
| Checks and desks | `agents/` |
| Firm rules | `env/grader.py`, `brain/dynamic_weight_net.py` |
| Learned weights, training | `brain/dynamic_weight_net.py`, `brain/grpo_trainer.py` |
| Certificate, monitor | `brain/certificate.py`, `scripts/certify.py` |
| Receipt | `server/receipt.py` |
| One decision, start to finish | `server/decision.py` |
