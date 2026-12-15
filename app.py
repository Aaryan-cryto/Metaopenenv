"""
Sententia risk desk: Gradio UI and the OpenEnv/REST API on one port.

  python app.py            UI at /, API routes as in server/app.py

Everything a visitor enters (portfolio, uploaded dataset, dissent history) lives
in their own gr.State. Nothing is shared between browser sessions.
"""

import json
import logging
import os

# Avoid runtime pyi generation in Gradio on startup (can stall on some environments).
os.environ.setdefault("GRADIO_SKIP_RUNTIME_PYI", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from dotenv import load_dotenv

load_dotenv()

import gradio as gr
import pandas as pd
import uvicorn
from pydantic import ValidationError

from brain.state_builder import PortfolioState
from env.action import LoanAction
from env.loan_env import LoanApprovalEnv
from env.observation import LoanObservation
from server.app import app as api
from server.decision import Decision, decide_application

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

DEMO_MODE = LoanApprovalEnv().demo_mode
AUTO_ACTION = "Auto (Dynamic Weights)"
FIELD_NAMES = list(LoanObservation.model_fields)
MAX_DATASET_ROWS = 10_000

DECIDED_BY = {
    "mortgage_mode": "Collateral covers 1.3x the loan, auto-approved",
    "kyc_veto": "Failed bank KYC, rejected whatever the votes or operator say",
    "policy_veto": "Breaches written lending policy (age, term or repayment age)",
    "operator": "Operator override",
    "learned_weights": "GRPO-trained council weights",
    "confidence_weights": "Council confidence weights",
}


def new_session() -> dict:
    return {"portfolio": PortfolioState(), "dissents": [], "rows": [], "next_row": 0}


def first_error(exc: ValidationError) -> str:
    err = exc.errors()[0]
    return f"{'.'.join(map(str, err['loc']))}: {err['msg']}"


# ═══════════════════════════════════════════════════════════════
# GRADIO HELPERS
# ═══════════════════════════════════════════════════════════════


def format_financial_table(obs: LoanObservation) -> list:
    """Format financial fields as table rows."""
    return [
        ["Income", f"₹{obs.income:,.0f}"],
        ["Credit Score", str(obs.credit_score)],
        ["Employment Years", str(obs.employment_years)],
        ["Loan Type", obs.loan_type],
        ["Loan Amount", f"₹{obs.loan_amount:,.0f}"],
        ["Mortgage Value", f"₹{obs.mortgage_value:,.0f}"],
        ["Loan Term", f"{obs.loan_term} years"],
        ["Existing Debt", f"₹{obs.existing_debt:,.0f}"],
        ["Age", str(obs.age)],
        ["Monthly Expenses", f"₹{obs.monthly_expenses:,.0f}"],
        ["Dependents", str(obs.num_dependents)],
        ["Previous Defaults", str(obs.previous_defaults)],
        ["GST Registered", "✅ Yes" if obs.gst_registered else "❌ No"],
        ["ITR Filed Years", str(obs.itr_filed_years)],
        ["Customer Score", f"{obs.customer_score:.2f}"],
    ]


def format_behavioral_table(obs: LoanObservation) -> list:
    """Format behavioral fields as table rows."""
    return [
        ["Spending Volatility", f"{obs.spending_volatility:.3f}"],
        ["Loan Purpose Clarity", f"{obs.loan_purpose_clarity:.3f}"],
        ["Application Consistency", f"{obs.application_consistency:.3f}"],
        ["Bank KYC Status", obs.bank_kyc_status],
    ]


def format_sub_reports(decision: Decision) -> tuple:
    """Split sub-agent reports into risk, fraud and policy tables."""
    rows = [
        [r.agent_name, r.recommendation, f"{r.confidence:.2f}", ", ".join(r.key_flags[:3])]
        for r in decision.sub_reports
    ]
    return rows[:3], rows[3:6], rows[6:]


def format_receipt(decision: Decision) -> str:
    r = decision.receipt
    lines = ["**Why**", *[f"- {reason}" for reason in r.reasons or ["No specialist finding on record."]]]
    if r.pivotal:
        lines += ["", "**Who tipped it**"] + [
            f"- Without the {desk.removesuffix('Agent')} desk: `{outcome.value}`"
            for desk, outcome in r.pivotal.items()
        ]
    if r.recourse:
        lines += ["", "**What would change it** (any one of these, all else equal)"] + [
            f"- {item.field.replace('_', ' ').capitalize()}: {item.current:,.0f} → {item.needed:,.0f}"
            for item in r.recourse
        ]
    return "\n".join(lines)


def format_head(decision: Decision, name: str) -> str:
    head = decision.heads.get(name)
    if head is None:
        return "Not consulted: mortgage mode."
    return (
        f"VOTE: {head.vote.value} (Weight: {head.weight:.2f}, "
        f"Confidence: {head.confidence:.2f}, Source: {head.source})\n"
        f"REASON: {head.reasoning}"
    )


def portfolio_stats(session: dict) -> tuple:
    p = session["portfolio"]
    return p.total_approved, p.total_rejected, p.total_reviewed, p.avg_reward_last_10


def analyze(session: dict, *inputs):
    """Decide the applicant in the form. Inputs: 19 fields, action, 3 weights."""
    fields = dict(zip(FIELD_NAMES, inputs))
    selected_action, risk_weight, fraud_weight, policy_weight = inputs[len(FIELD_NAMES):]
    try:
        obs = LoanObservation.model_validate(fields)
    except ValidationError as exc:
        raise gr.Error(f"Invalid input. {first_error(exc)}") from exc

    decision = decide_application(
        obs,
        session["portfolio"],
        multipliers={
            "RiskAgent": risk_weight, "FraudAgent": fraud_weight, "PolicyAgent": policy_weight,
        },
        override=None if selected_action == AUTO_ACTION else LoanAction(selected_action),
    )

    text = f"⚖️ FINAL DECISION: {decision.action.value}\n{DECIDED_BY[decision.decided_by]}"
    if decision.review_note:
        text += f"\n{'👤 Needs a person' if decision.needs_review else '✅ May be automated'}: {decision.review_note}"
    if decision.council_recommendation:
        agreed = decision.action == decision.council_recommendation
        text += (
            f"\n{'✅ Agrees with' if agreed else '⚠️ Overrides'} the council majority "
            f"({decision.council_recommendation.value})"
        )
    if decision.dissent:
        text += f"\n🔴 DISSENT: {decision.dissent.dissenting_agent}"
        session["dissents"] = (session["dissents"] + [decision.dissent.model_dump()])[-10:]

    return (
        session,
        format_financial_table(obs),
        format_behavioral_table(obs),
        *format_sub_reports(decision),
        format_head(decision, "RiskAgent"),
        format_head(decision, "FraudAgent"),
        format_head(decision, "PolicyAgent"),
        text,
        decision.reward,
        decision.reason,
        format_receipt(decision),
        session["dissents"],
        *portfolio_stats(session),
        decision.uncertainty,
        decision.decision_id,
    )


def reset_portfolio(session: dict):
    session["portfolio"] = PortfolioState()
    return (session, *portfolio_stats(session))


def export_dissent(session: dict):
    return gr.update(value=json.dumps(session["dissents"], indent=2), visible=True)


def handle_dataset_upload(session: dict, path: str):
    """Load a CSV or JSON file. Missing columns are an error, never a default."""
    try:
        df = pd.read_json(path) if path.endswith(".json") else pd.read_csv(path)
    except (ValueError, OSError) as exc:
        return session, f"Could not read the file: {exc}"
    missing = [c for c in FIELD_NAMES if c not in df.columns]
    if missing:
        return session, f"Not loaded. Missing columns: {', '.join(missing)}"
    if len(df) > MAX_DATASET_ROWS:
        return session, f"Not loaded. {len(df)} rows is over the {MAX_DATASET_ROWS} limit."
    session["rows"] = df[FIELD_NAMES].to_dict("records")
    session["next_row"] = 0
    return session, f"Loaded {len(df)} rows. Click 'Load Next Row'."


def load_next_from_dataset(session: dict):
    """Fill the form with the next row, or report why that row is invalid."""
    unchanged = [gr.update()] * len(FIELD_NAMES)
    rows = session["rows"]
    if not rows:
        return (session, "No dataset loaded.", *unchanged)
    i = session["next_row"] % len(rows)
    session["next_row"] = i + 1
    try:
        obs = LoanObservation.model_validate(rows[i])
    except ValidationError as exc:
        return (session, f"Row {i + 1}/{len(rows)} skipped. {first_error(exc)}", *unchanged)
    return (session, f"Loaded row {i + 1}/{len(rows)}", *obs.model_dump().values())


def load_synthetic():
    return tuple(LoanApprovalEnv(seed=None, use_llm=False).reset().model_dump().values())


def create_gradio_app() -> gr.Blocks:
    """Build the Gradio interface."""
    with gr.Blocks(
        title="Sententia: AI credit committee",
    ) as demo:
        session = gr.State(new_session)

        # ── HEADER ──────────────────────────────────────────
        if DEMO_MODE:
            gr.Markdown(
                "## ⚠️ DEMO MODE: no Hugging Face token. "
                "Council heads use their rule-based logic.",
                elem_classes=["demo-banner"],
            )

        gr.Markdown(
            "# Sententia\n"
            "Nine specialist checks, three council heads, one accountable decision. "
            "The weight given to each head is learned with GRPO on simulated loan outcomes."
        )

        # ── MANUAL ENTRY / DATASET INPUT ────────────────────
        gr.Markdown("---")
        gr.Markdown("### 📝 Applicant Data Entry / Dataset Upload")
        with gr.Accordion("Upload Dataset (CSV/JSON)", open=False):
            with gr.Row():
                dataset_file = gr.File(label="Upload Dataset File", file_types=[".csv", ".json"])
            with gr.Row():
                upload_status = gr.Textbox(label="Dataset Status", interactive=False)
            with gr.Row():
                load_next_btn = gr.Button("⬇️ Load Next Row from Dataset")
        synthetic_btn = gr.Button("🎲 Fill with a synthetic applicant", size="sm")

        with gr.Accordion("Manual Data Entry", open=True):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Financial Data")
                    inp_income = gr.Number(label="Income", value=90000)
                    inp_credit_score = gr.Number(label="Credit Score", value=718)
                    inp_employment_years = gr.Number(label="Employment Years", value=8)
                    inp_loan_amount = gr.Number(label="Loan Amount", value=480000)
                    inp_loan_type = gr.Dropdown(choices=["Personal", "Business", "Mortgage", "Auto", "Student", "Home/Land"], value="Personal", label="Loan Type")
                    inp_mortgage_value = gr.Number(label="Mortgage Value", value=0)
                    inp_loan_term = gr.Number(label="Loan Term", value=15)
                    inp_existing_debt = gr.Number(label="Existing Debt", value=10000)
                    inp_age = gr.Number(label="Age", value=35)
                    inp_monthly_expenses = gr.Number(label="Monthly Expenses", value=3000)
                with gr.Column():
                    gr.Markdown("#### Additional Info & Behavioral Data")
                    inp_num_dependents = gr.Number(label="Dependents", value=1)
                    inp_previous_defaults = gr.Number(label="Previous Defaults", value=0)
                    inp_gst_registered = gr.Checkbox(label="GST Registered", value=False)
                    inp_itr_filed_years = gr.Number(label="ITR Filed Years", value=5)
                    inp_customer_score = gr.Slider(minimum=0, maximum=1, value=0.8, label="Customer Score")
                    inp_spending_volatility = gr.Slider(minimum=0, maximum=1, value=0.81, label="Spending Volatility")
                    inp_loan_purpose_clarity = gr.Slider(minimum=0, maximum=1, value=0.5, label="Loan Purpose Clarity")
                    inp_application_consistency = gr.Slider(minimum=0, maximum=1, value=0.27, label="Application Consistency")
                    inp_bank_kyc_status = gr.Dropdown(choices=["VERIFIED", "PENDING", "FAILED"], value="PENDING", label="Bank KYC Status")

        # ── Desk emphasis ──────────────────────────
        gr.Markdown("---")
        with gr.Accordion("⚖️ Desk Emphasis (relative, equal values are neutral)", open=True):
            gr.Markdown("Scales each head agent's weight on top of the learned or confidence weights.")
            with gr.Row():
                weight_sliders = [
                    gr.Slider(minimum=0, maximum=100, step=1, value=50, label=f"{desk} Desk")
                    for desk in ("Risk", "Fraud", "Policy")
                ]

        # ── CONTROLS ────────────────────────────────────────
        gr.Markdown("---")
        with gr.Row():
            action_radio = gr.Radio(
                choices=[
                    AUTO_ACTION,
                    *[a.value for a in LoanAction],
                ],
                value=AUTO_ACTION,
                label="Action Selection",
            )
        with gr.Row():
            next_btn = gr.Button(
                "🚀 Analyze", variant="primary", size="lg"
            )
            reset_btn = gr.Button("🔄 Reset Portfolio", size="sm")
            export_btn = gr.Button("📤 Export Dissent", size="sm")

        # ── Weighted Engine Decision ───────────────
        gr.Markdown("---")
        gr.Markdown("### 🧠 Weighted Engine Decision")
        brain_decision_box = gr.Textbox(
            label="⚖️ WEIGHTED FINAL DECISION",
            interactive=False,
            lines=3,
        )
        with gr.Row():
            reward_box = gr.Number(
                label="💰 Reward Score", interactive=False
            )
            reason_box = gr.Textbox(
                label="📝 Reason", interactive=False
            )

        gr.Markdown("### 🧾 Decision Receipt")
        receipt_box = gr.Markdown("Analyze an applicant to see why, who tipped it and what would change it.")

        # ── Council Vote ───────────────────────────
        gr.Markdown("---")
        gr.Markdown("### 🗳️ Council Vote")
        with gr.Row():
            risk_vote_box = gr.Textbox(
                label="🔴 Risk Agent", interactive=False, lines=6, max_lines=12
            )
            fraud_vote_box = gr.Textbox(
                label="🟡 Fraud Agent", interactive=False, lines=6, max_lines=12
            )
            policy_vote_box = gr.Textbox(
                label="🔵 Policy Agent", interactive=False, lines=6, max_lines=12
            )

        # ── Applicant Profile ──────────────────────
        with gr.Row():
            with gr.Column(scale=1, elem_classes=["financial-profile-column"]):
                gr.Markdown("### 📋 Financial Data")
                financial_df = gr.Dataframe(
                    headers=["Field", "Value"],
                    label="Financial Profile",
                    interactive=False,
                    column_widths=["55%", "45%"],
                    wrap=True,
                    max_height=900,
                    elem_classes=["financial-profile-panel"],
                )
            with gr.Column(scale=1, elem_classes=["behavioral-profile-column"]):
                gr.Markdown("### 🧠 Behavioral Signals")
                behavioral_df = gr.Dataframe(
                    headers=["Field", "Value"],
                    label="Behavioral Profile",
                    interactive=False,
                    column_widths=["55%", "45%"],
                    wrap=True,
                    max_height=900,
                    elem_classes=["behavioral-profile-panel"],
                )

        # ── Sub-Agent Reports ──────────────────────
        gr.Markdown("---")
        gr.Markdown("### 🔍 Sub-Agent Reports")
        with gr.Row():
            with gr.Accordion("📊 Risk Sub-Agents", open=False):
                risk_sub_df = gr.Dataframe(
                    headers=["Agent", "Rec", "Conf", "Flags"],
                    label="Risk",
                    interactive=False,
                    wrap=True,
                    max_height=600,
                )
            with gr.Accordion("🕵️ Fraud Sub-Agents", open=False):
                fraud_sub_df = gr.Dataframe(
                    headers=["Agent", "Rec", "Conf", "Flags"],
                    label="Fraud",
                    interactive=False,
                    wrap=True,
                    max_height=600,
                )
            with gr.Accordion("📜 Policy Sub-Agents", open=False):
                policy_sub_df = gr.Dataframe(
                    headers=["Agent", "Rec", "Conf", "Flags"],
                    label="Policy",
                    interactive=False,
                    wrap=True,
                    max_height=600,
                )

        # ── Dissent Log ────────────────────────────
        gr.Markdown("---")
        gr.Markdown("### 📜 Dissent Log (Last 10)")
        dissent_json = gr.JSON(label="Dissent History")

        # ── Portfolio Health ───────────────────────
        gr.Markdown("---")
        gr.Markdown("### 📊 Portfolio Health")
        with gr.Row():
            approved_box = gr.Number(
                label="✅ Approved", interactive=False
            )
            rejected_box = gr.Number(
                label="❌ Rejected", interactive=False
            )
            reviewed_box = gr.Number(
                label="🔍 Reviewed", interactive=False
            )
            avg_reward_box = gr.Number(
                label="📈 Avg Reward (Last 10)",
                interactive=False,
            )

        # ── Decision record ────────────────────────
        with gr.Row():
            uncertainty_box = gr.Number(label="🎯 Council Uncertainty", interactive=False)
            decision_id_box = gr.Textbox(
                label="🧾 Decision ID (matches logs/rl_trace.jsonl)", interactive=False
            )

        export_output = gr.Textbox(
            label="Exported Dissent JSON",
            visible=False,
        )

        # ── WIRING ──────────────────────────────────────────
        # Same order as LoanObservation.model_fields.
        input_fields = [
            inp_income, inp_credit_score, inp_employment_years, inp_loan_amount, inp_loan_type,
            inp_mortgage_value, inp_loan_term, inp_existing_debt, inp_age, inp_monthly_expenses,
            inp_num_dependents, inp_previous_defaults, inp_gst_registered, inp_itr_filed_years,
            inp_customer_score, inp_spending_volatility, inp_loan_purpose_clarity,
            inp_application_consistency, inp_bank_kyc_status,
        ]
        portfolio_boxes = [approved_box, rejected_box, reviewed_box, avg_reward_box]

        # Private: Gradio's own API would otherwise be a way around APP_API_KEY.
        private = dict(api_visibility="private")
        dataset_file.upload(
            handle_dataset_upload, [session, dataset_file], [session, upload_status], **private
        )
        load_next_btn.click(
            load_next_from_dataset, [session], [session, upload_status, *input_fields], **private
        )
        synthetic_btn.click(load_synthetic, None, input_fields, **private)
        next_btn.click(
            analyze,
            [session, *input_fields, action_radio, *weight_sliders],
            [
                session, financial_df, behavioral_df,
                risk_sub_df, fraud_sub_df, policy_sub_df,
                risk_vote_box, fraud_vote_box, policy_vote_box,
                brain_decision_box, reward_box, reason_box, receipt_box, dissent_json,
                *portfolio_boxes, uncertainty_box, decision_id_box,
            ],
            **private,
        )
        reset_btn.click(reset_portfolio, [session], [session, *portfolio_boxes], **private)
        export_btn.click(export_dissent, [session], [export_output], **private)

    return demo


def build_app():
    """Mount the UI on the API so both share one port."""
    username, password = os.getenv("APP_UI_USERNAME"), os.getenv("APP_UI_PASSWORD")
    auth = (username, password) if username and password else None
    return gr.mount_gradio_app(api, create_gradio_app(), path="/", auth=auth)


app = build_app()

if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "7860")))
