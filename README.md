---
title: Sententia MetaOpenEnv
emoji: ⚖️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Sententia

**A credit committee of AI agents where disagreement is the product, not the noise.**

Most multi-agent systems vote and throw the minority away. Sententia keeps the argument. It learns which desk to trust for each loan, shows who tipped the decision, and measures in money what listening to the dissenter was worth.

[Pitch](docs/PITCH.md) · [Quick start](#quick-start) · [Hackathon write-up](sententia-blog.md)

## The loan at 11:42 pm

Credit score 718, eight years in one job, no defaults. The Risk desk approves. The Policy desk approves. The Fraud desk objects: the application contradicts itself, spending is erratic and identity checks are pending. A majority vote funds the loan. Sententia does not, and says exactly why:

![Decision receipt for the 11:42 pm loan](docs/receipt.jpg)

## Workflow: deliberate, weigh, account, learn

```mermaid
flowchart TB
    APP(["Loan application<br/>19 validated fields"])

    subgraph D["1 · DELIBERATE: three desks that are allowed to disagree"]
        direction TB
        RISK["<b>Risk desk</b><br/>credit, income, debt"]
        FRAUD["<b>Fraud desk</b><br/>patterns, consistency, KYC"]
        POLICY["<b>Policy desk</b><br/>compliance, term, collateral"]
    end

    subgraph W["2 · WEIGH: trust is set per loan, rules come first"]
        direction LR
        RULES{"KYC failed or<br/>policy breached?"}
        TRUST["<b>Learned trust</b><br/>how much each desk<br/>counts on this loan"]
        STOP["<b>Stop</b><br/>no vote can<br/>overturn this"]
        RULES -- no --> TRUST
        RULES -- yes --> STOP
    end

    subgraph O["DECISION"]
        direction TB
        APPROVE(["APPROVE"])
        MORE(["REQUEST MORE INFO<br/>same applicant returns, verified"])
        REJECT(["REJECT"])
    end

    subgraph A["3 · ACCOUNT: every decision leaves a receipt"]
        direction TB
        WHY["<b>Why</b><br/>findings behind<br/>the outcome"]
        WHO["<b>Who tipped it</b><br/>silence each desk<br/>and decide again"]
        HOW["<b>What would change it</b><br/>smallest change that<br/>gets an approval"]
    end

    subgraph L["4 · LEARN FROM THE ARGUMENT"]
        direction TB
        LEDGER[("Dissent ledger<br/>and decision trace")]
        WORTH["<b>Price of dissent</b><br/>was the minority right,<br/>and what was it worth?"]
        FAIR["<b>Fairness check</b><br/>who was treated<br/>differently, and why?"]
    end

    APP --> D
    D == "votes, confidence, reasons" ==> W
    W ==> O
    O ==> A
    A ==> L

    classDef desk fill:#E3EEF1,stroke:#1F6F8B,color:#12262B
    classDef weigh fill:#FBEBD3,stroke:#B86E00,color:#12262B
    classDef out fill:#12262B,stroke:#12262B,color:#F3F6F5
    classDef account fill:#E6F0E4,stroke:#3E7C3A,color:#12262B
    classDef learn fill:#EFE6F3,stroke:#7A4B91,color:#12262B
    class RISK,FRAUD,POLICY desk
    class RULES,TRUST,STOP weigh
    class APP,APPROVE,MORE,REJECT out
    class WHY,WHO,HOW account
    class LEDGER,WORTH,FAIR learn
    style D fill:transparent,stroke:#1F6F8B
    style W fill:transparent,stroke:#B86E00
    style O fill:transparent,stroke:#7D8F94
    style A fill:transparent,stroke:#3E7C3A
    style L fill:transparent,stroke:#7A4B91
```

Step 4 runs on simulated applicants, where the true outcome is known. It reports; it does not retrain anything.

| Step | What is different here | Where |
|---|---|---|
| **Learned trust** | A network sets how loud each desk speaks, but it can only choose an outcome some desk argued for. | [`brain/dynamic_weight_net.py`](brain/dynamic_weight_net.py) |
| **Decision receipt** | Pivots and recourse come from re-running the decision, not from asking a model to explain itself. Tests replay them through the real pipeline. | [`server/receipt.py`](server/receipt.py) |
| **Price of dissent** | Siding with a minority has a measured value, loan by loan. | [`scripts/audit.py`](scripts/audit.py) |
| **No coaching for fraud** | If strong fraud signals are present, the receipt gives reasons but no advice on how to get approved. | [`server/receipt.py`](server/receipt.py) |

## What dissent is worth

20,000 simulated applicants, decided one at a time. Vetoed applications are left out, and value uses the default probability that the agents never see.

| Who wanted to fund the loan | Loans | Expected profit per loan |
|---|---:|---:|
| Majority and engine agree to fund | 8,753 | +11,789 ± 946 |
| **Majority would fund, engine sides with the dissent** | 2,096 | **-86,582 ± 5,170** |
| Engine funds against the majority | 939 | +6,719 ± 2,391 |
| Neither funds | 1,298 | -78,124 ± 6,859 |

The loans the majority wanted and the engine refused would have lost about 86,600 each on average. The loans it funded against the majority were still profitable.

## Who is treated differently

The same audit splits approval rates by age. The four-fifths rule of thumb flags a ratio below 0.80.

| Approval rate | 18-29 | 30-39 | 40-49 | 50-65 | Lowest / highest |
|---|---:|---:|---:|---:|---:|
| Creditworthy applicants | 54.9% | 68.2% | 66.4% | 32.0% | **0.47** |
| Creditworthy and inside written policy | 90.0% | 89.0% | 88.5% | 88.5% | 0.98 |

The learned weights treat age bands almost alike. **The gap comes from the written age rules** (age 21 to 60, repaid by 70), which this project inherited. A lender should review those rules before using them. The simulator does not link age to default, so this tests the engine, not the real world.

## Profit

Average simulated profit per episode (24 applicants, 1,000,000 starting capital) on 500 held-out seeds. Every policy faces the same applicants and the same hard vetoes.

| Policy | Profit (95% CI) | Default rate | Fraud in book | Loans funded |
|---|---:|---:|---:|---:|
| **GRPO-trained weights** | **114,910 ± 18,673** | 12.4% | 2.1% | 10.6 |
| Best fixed weights (grid search) | 64,132 ± 16,129 | 10.4% | 2.6% | 7.0 |
| Hand-written reward rubric | 34,233 ± 17,546 | 15.4% | 8.3% | 5.7 |
| Fraud desk alone | 32,420 ± 21,507 | 16.7% | 1.8% | 11.5 |
| Confidence weighting (the hackathon engine) | -27,821 ± 23,033 | 17.8% | 5.4% | 10.4 |
| Council majority vote | -66,782 ± 24,633 | 19.2% | 6.3% | 10.5 |

On the same applicants, the trained engine earns 142,731 ± 19,884 more per episode than the hackathon engine and 50,778 ± 12,668 more than the best fixed weights. Three independent training runs land between 114,910 and 119,650; the repository ships the first one, not the best one.

![Profit by policy](results/evaluation.png)
![Training curve](results/training_curve.png)

**These are simulator numbers.** The applicant model in [`env/data_generator.py`](env/data_generator.py) is synthetic and not calibrated to a real loan book. See [Limits](#limits) before drawing conclusions about real lending.

## Architecture

```mermaid
flowchart TD
    UI["Gradio risk desk"] --> GATE
    REST["POST /decide"] --> GATE
    AGENT["RL agents, OpenEnv client"] --> GATE
    GATE["API key, UI login, rate limit, input validation"]

    GATE --> DEC["server/decision.py<br/>one real application"]
    GATE --> OE["server/environment.py<br/>one environment per /ws session"]

    DEC --> L1
    OE --> L1

    subgraph L1["Level 1: nine rule-based checks"]
        R["Risk desk<br/>credit, income, debt"]
        F["Fraud desk<br/>patterns, consistency, KYC"]
        P["Policy desk<br/>compliance, term, LTV"]
    end

    subgraph L2["Level 2: council heads (LLM, or rules as fallback)"]
        RA["RiskAgent"]
        FA["FraudAgent"]
        PA["PolicyAgent"]
    end

    R --> RA
    F --> FA
    P --> PA

    subgraph L3["Level 3: decision engine"]
        VETO{"Failed KYC or<br/>policy breach?"}
        NET["GRPO-trained weight network<br/>31 state features + 3 confidences"]
        VOTE["Heaviest vote wins"]
    end

    RA & FA & PA --> VETO
    VETO -- yes --> REJ["REJECT"]
    VETO -- no --> NET --> VOTE
    VOTE --> OUT["APPROVE, REJECT or<br/>REQUEST_MORE_INFO"]
    OUT --> LOG[("Decision trace and dissent log")]
    REJ --> LOG
```

## How the learning works

### The task

`portfolio` is a sequential decision problem ([`env/portfolio_env.py`](env/portfolio_env.py)):

- **State:** 31 features covering the applicant, the council's votes, free capital and progress through the queue.
- **Actions:** `APPROVE` locks the loan amount until eight more applicants have been decided. `REJECT` is free. `REQUEST_MORE_INFO` costs 2,500, resolves pending KYC and removes measurement noise, and the same applicant comes back.
- **Reward:** realised profit or loss divided by 500,000. Whether an applicant is a fraudster or will default is hidden.
- **End:** 24 applicants, or ruin when equity drops below 40% of the start.

`easy`, `medium` and `hard` are single decisions graded by a rubric.

### The policy

The network outputs three weights that sum to one. The chance of an action is the total weight of the heads that voted for it:

```
pi(a | s) = sum over heads i of  w_i(s) * [vote_i = a]
```

So the network cannot invent an action that no head proposed, and its weights explain each decision.

### The training loop

```mermaid
flowchart LR
    SEED["16 seeds"] --> ROLL["8 sibling rollouts per seed<br/>same applicants, sampled actions"]
    ROLL --> RET["Discounted profit<br/>from each applicant on"]
    RET --> ADV["Advantage = return minus<br/>the siblings' average"]
    ADV --> UPD["Clipped policy update<br/>+ KL to equal weights"]
    UPD --> ROLL
    UPD --> VAL["Every 10 iterations:<br/>validation seeds"]
    VAL --> CKPT["Best checkpoint<br/>weight_net.json"]
    CKPT --> TEST["Test seeds, once:<br/>scripts/evaluate.py"]
```

GRPO (Group Relative Policy Optimization) uses sibling rollouts as the baseline, so there is no critic to train. Advantages are scaled per batch, not per group, because siblings that agree would otherwise have their outcome noise scaled up to full size. Training takes about a minute and a half on a laptop CPU.

### What it learned

On validation episodes where the heads disagree, the Fraud desk carries 88% of the weight on average, the Risk desk 12% and the Policy desk almost none. Followed alone, the Policy desk's vote is the worst policy in the benchmark (-133,255). That is why written policy (age 21 to 60, repaid by 70, at most 25 years) is a hard veto here and not a vote the network could learn to ignore.

### Training the LLM heads

[`scripts/train_grpo_llm.py`](scripts/train_grpo_llm.py) runs TRL's `GRPOTrainer` on one head at a time and scores each completion live in the simulator. The loop is tested end to end with a tiny random model. **No GRPO-trained LLM head has been produced yet**; that needs a GPU run.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.10+.

```bash
git clone https://github.com/Aaryan-cryto/Metaopenenv.git
cd Metaopenenv
uv sync
uv run python app.py          # UI and API on http://localhost:7860
```

It runs without any token; the council then votes by its rules. Copy `.env.example` to `.env` to add LLM heads, an API key or a UI login.

```bash
docker build -t sententia .
docker run -p 7860:7860 -e APP_API_KEY=choose-a-key sententia
```

### Decide one application

```bash
curl -s localhost:7860/decide -H 'content-type: application/json' -H "X-API-Key: $APP_API_KEY" -d '{
  "applicant": {
    "income": 90000, "credit_score": 718, "employment_years": 8, "loan_amount": 480000,
    "loan_type": "Personal", "mortgage_value": 0, "loan_term": 15, "existing_debt": 10000,
    "age": 35, "monthly_expenses": 3000, "num_dependents": 1, "previous_defaults": 0,
    "gst_registered": false, "itr_filed_years": 5, "customer_score": 0.8,
    "spending_volatility": 0.81, "loan_purpose_clarity": 0.5,
    "application_consistency": 0.27, "bank_kyc_status": "PENDING"
  }
}'
```

This is the 11:42 pm loan. The response holds the decision, each desk's vote and weight, and the receipt:

```json
"receipt": {
  "reasons": ["One fraud pattern detected ...", "One consistency issue found ...", "Bank KYC verification is still pending ..."],
  "pivotal": {"FraudAgent": "APPROVE"},
  "recourse": []
}
```

`pivotal` reads: without the Fraud desk, this would have been approved. `recourse` is empty because the fraud signals are strong.

### Use it as an OpenEnv environment

```python
from client import SententiaEnv
from models import SententiaAction

with SententiaEnv(base_url="http://localhost:7860", api_key=None).sync() as env:
    result = env.reset(seed=7)                # task="portfolio" by default
    while not result.done:
        votes = list(result.observation.council_votes.values())
        result = env.step(SententiaAction(decision=max(set(votes), key=votes.count)))
    print(env.state().total_reward)
```

Use the client or `/ws` for episodes. OpenEnv's plain HTTP `/reset` and `/step` do not share state between requests.

### Reproduce the results

```bash
uv run python scripts/train_grpo.py
uv run --extra plots python scripts/evaluate.py
uv run python scripts/audit.py     # dissent and age audit, no training
uv run pytest
```

The extra runs in the results use `--seed 1` and `--seed 2` with their own `--out` and `--curve`; pass all checkpoints to `evaluate.py --checkpoint`. Last digits can differ across CPUs and PyTorch versions.

## Project layout

```
agents/      Level 1 checks, Level 2 heads, voting and dissent
brain/       state vector, weight network, GRPO trainer, evaluation, rubric reward
env/         applicant simulator, rubric tasks, portfolio task
server/      OpenEnv server, /decide, decision receipts, API key check
app.py       Gradio UI mounted on the same server
scripts/     evaluate, audit, inference, train_grpo, train_grpo_llm
checkpoints/ trained weight network (JSON)
```

## Operations

| Concern | Behaviour |
|---|---|
| Access | `APP_API_KEY` protects every route that does work, `/ws` included. `APP_UI_USERNAME` and `APP_UI_PASSWORD` protect the UI. Both are off until you set them. |
| Isolation | Each UI session and each `/ws` session has its own state. |
| LLM failure | A timeout, an error or a reply without a decision puts that head on its rules for that vote. Each vote records `llm` or `rules`. |
| Learned weights and LLMs | The network was trained on rule-based votes, so any LLM vote switches that decision to confidence weighting. `DYNAMIC_WEIGHT_USE_NEURAL=true` overrides this. |
| Audit | `logs/rl_trace.jsonl` holds one line per decision, without raw applicant fields. Mortgage-mode approvals are logged without votes, because the council is skipped. Mount a volume to keep it. |
| Health | `GET /health`, also used by the container health check. |
| CI | Lint, tests, `openenv validate`, a short training run, and a container build with a health check. |

## Limits

- **Simulated outcomes.** Default, fraud and recovery rates are assumptions. Before real use, refit the simulator or retrain on a lender's own outcomes, then validate on loans the model never saw.
- **Trained for profit, not the rubric.** On the rubric-graded `hard` task the trained engine scores 0.45, about the same as confidence weighting (0.47); the best possible is 0.59.
- **Fairness is only tested in simulation, and only for age.** The inherited age rules fail the four-fifths check above. Receipts give reasons and recourse, but they are not legally reviewed adverse-action notices.
- **Single process.** Rate limits and logs are local to one container.

## Related work

Credit committees of agents, structured debate, RL for underwriting and counterfactual explanation all exist on their own. The closest published work we found:

- [MASCA](https://arxiv.org/abs/2507.22758): layered LLM agents for credit assessment.
- [Structured debate for corporate credit](https://arxiv.org/abs/2510.17108): agents argue both sides of a credit case.
- [FinCom](https://arxiv.org/abs/2606.00939): financial agents must critique or commit.
- [ARGORA](https://arxiv.org/abs/2601.21533): removes arguments and recomputes the outcome to see which ones mattered.
- [RL in credit scoring and underwriting](https://arxiv.org/abs/2212.07632): underwriting framed as reinforcement learning.

In a short search we did not find one that combines learned per-loan trust, replayed decision receipts and a measured price of dissent in an open environment. That is not a full literature review.

Built at the Meta PyTorch OpenEnv Hackathon × Scaler School of Technology.
