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

**An OpenEnv credit committee that learns whose judgement to trust.**

Nine specialist checks feed three council heads (Risk, Fraud, Policy). The heads vote, and a small network trained with GRPO decides how much each vote counts for this applicant, in this portfolio. Every decision traces back to a head that argued for it or to a written rule.

[Pitch](docs/PITCH.md) · [Hackathon write-up](sententia-blog.md)

## Results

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

## Decision workflow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant D as Decision service
    participant S as Nine checks
    participant H as Three heads
    participant E as Weight engine
    participant T as Trace log

    C->>D: applicant (19 validated fields)
    alt collateral covers 1.3x the loan, no fraud signal, no policy breach
        D-->>C: APPROVE (mortgage_mode)
    else full pipeline
        D->>S: analyze
        S-->>H: reports per desk
        H->>H: LLM vote, or rules if there is no LLM or it fails
        H-->>E: votes, confidences, source
        E->>E: veto on failed KYC or policy breach
        E->>E: learned weights (confidence weights if an LLM voted)
        E-->>D: action, weights, uncertainty
        Note over D: an operator may override anything except failed KYC
        D->>T: append votes, weights, outcome
        D-->>C: decision with reasons and any dissent
    end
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

Risk and Policy vote to approve this one. Fraud dissents, the trained engine sides with Fraud, and the answer is `REJECT`.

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
uv run pytest
```

The extra runs in the results use `--seed 1` and `--seed 2` with their own `--out` and `--curve`; pass all checkpoints to `evaluate.py --checkpoint`. Last digits can differ across CPUs and PyTorch versions.

## Project layout

```
agents/      Level 1 checks, Level 2 heads, voting and dissent
brain/       state vector, weight network, GRPO trainer, evaluation, rubric reward
env/         applicant simulator, rubric tasks, portfolio task
server/      OpenEnv server, /decide, API key check
app.py       Gradio UI mounted on the same server
scripts/     train_grpo, evaluate, inference, train_grpo_llm
checkpoints/ trained weight network (JSON)
```

## Operations

| Concern | Behaviour |
|---|---|
| Access | `APP_API_KEY` protects every route that does work, `/ws` included. `APP_UI_USERNAME` and `APP_UI_PASSWORD` protect the UI. Both are off until you set them. |
| Isolation | Each UI session and each `/ws` session has its own state. |
| LLM failure | A timeout, an error or a reply without a decision puts that head on its rules for that vote. Each vote records `llm` or `rules`. |
| Learned weights and LLMs | The network was trained on rule-based votes, so any LLM vote switches that decision to confidence weighting. `DYNAMIC_WEIGHT_USE_NEURAL=true` overrides this. |
| Audit | `logs/rl_trace.jsonl` holds one line per council decision, without raw applicant fields. Mortgage-mode approvals skip the council and are not traced. Mount a volume to keep it. |
| Health | `GET /health`, also used by the container health check. |
| CI | Lint, tests, `openenv validate`, a short training run, and a container build with a health check. |

## Limits

- **Simulated outcomes.** Default, fraud and recovery rates are assumptions. Before real use, refit the simulator or retrain on a lender's own outcomes, then validate on loans the model never saw.
- **Trained for profit, not the rubric.** On the rubric-graded `hard` task the trained engine scores 0.45, about the same as confidence weighting (0.47); the best possible is 0.59.
- **Fairness is untested.** Age is an input and a policy rule. A lender needs a fair-lending review and adverse-action reasons before this touches a real applicant.
- **Single process.** Rate limits and logs are local to one container.

Built at the Meta PyTorch OpenEnv Hackathon × Scaler School of Technology.
