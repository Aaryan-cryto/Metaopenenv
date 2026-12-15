import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server.app import app
from server.decision import decide_application
from env.action import LoanAction


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_decide(client, applicant):
    body = {"applicant": applicant().model_dump()}
    out = client.post("/decide", json=body).json()
    assert out["action"] == "APPROVE" and out["decided_by"] == "learned_weights"
    assert set(out["heads"]) == {"RiskAgent", "FraudAgent", "PolicyAgent"}
    assert len(out["sub_reports"]) == 9


def test_decide_rejects_bad_input(client, applicant):
    body = {"applicant": {**applicant().model_dump(), "loan_term": 0}}
    assert client.post("/decide", json=body).status_code == 422


def test_operator_cannot_override_failed_kyc(applicant):
    bad = applicant(bank_kyc_status="FAILED", mortgage_value=900_000)
    decision = decide_application(bad, override=LoanAction.APPROVE)
    assert decision.action == LoanAction.REJECT and decision.decided_by == "kyc_veto"
    breach = applicant(loan_term=30)
    assert decide_application(breach).decided_by == "policy_veto"
    assert decide_application(breach, override=LoanAction.APPROVE).decided_by == "operator"
    ok = decide_application(applicant(), override=LoanAction.REJECT)
    assert ok.action == LoanAction.REJECT and ok.decided_by == "operator"


def test_api_key_guards_http_and_websocket(client, applicant, monkeypatch):
    monkeypatch.setenv("APP_API_KEY", "test-key")
    body = {"applicant": applicant().model_dump()}
    assert client.get("/health").status_code == 200
    for path in ("/decide", "/decide/", "/reset", "/step"):
        assert client.post(path, json=body).status_code == 401, path
    assert client.post("/decide", json=body, headers={"X-API-Key": "test-key"}).status_code == 200
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws"):
        pass
    with client.websocket_connect("/ws", headers={"X-API-Key": "test-key"}) as ws:
        ws.send_json({"type": "reset", "data": {"seed": 1}})
        assert ws.receive_json()["type"] == "observation"


def test_websocket_sessions_are_isolated(client):
    def reset(ws, seed):
        ws.send_json({"type": "reset", "data": {"seed": seed}})
        return ws.receive_json()["data"]["observation"]["applicant"]

    def step(ws, decision):
        ws.send_json({"type": "step", "data": {"decision": decision}})
        return ws.receive_json()["data"]

    with client.websocket_connect("/ws") as a, client.websocket_connect("/ws") as b:
        first_a, first_b = reset(a, 1), reset(b, 2)
        assert first_a != first_b
        next_a = step(a, "REJECT")["observation"]["applicant"]
        assert reset(b, 1) == first_a
        assert step(b, "REJECT")["observation"]["applicant"] == next_a
        for _ in range(23):
            last = step(a, "REJECT")
        assert last["done"] and last["observation"]["applicant"] is None


def test_http_step_without_a_session_explains_itself(client):
    out = client.post("/step", json={"action": {"decision": "REJECT"}}).json()
    assert out["done"] and "/ws" in out["observation"]["message"]


def test_ui_sessions_and_dataset(applicant, tmp_path):
    import pandas as pd

    import app as ui

    one, two = ui.new_session(), ui.new_session()
    form = [*applicant().model_dump().values(), ui.AUTO_ACTION, 50, 50, 50]
    assert len(ui.analyze(one, *form)) == 19
    assert one["portfolio"].total_approved == 1 and two["portfolio"].total_approved == 0

    rows = [applicant().model_dump(), {**applicant().model_dump(), "loan_term": 0}]
    path = tmp_path / "d.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    _, status = ui.handle_dataset_upload(one, str(path))
    assert status.startswith("Loaded 2")
    assert ui.load_next_from_dataset(one)[2] == 80_000
    assert "skipped" in ui.load_next_from_dataset(one)[1]
    assert ui.load_next_from_dataset(two)[1] == "No dataset loaded."

    pd.DataFrame(rows).drop(columns="bank_kyc_status").to_csv(path, index=False)
    assert "bank_kyc_status" in ui.handle_dataset_upload(two, str(path))[1]
