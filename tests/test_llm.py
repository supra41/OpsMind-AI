"""LLM safeguards: schema, grounding, banned claims, fallback, probability never modified, no PII."""
import json
import urllib.error

import pytest

from src.llm_assistant import (CAVEAT, LLMClient, build_order_evidence, explain_order, grounding_problems,
                               order_schema)

EXPL = {
    "order_id": "abc123", "model_version": "test", "late_probability": 0.8213, "risk_category": "High",
    "baseline_probability": 0.088, "explanation_method": "test", "contribution_units": "probability",
    "top_factors": [
        {"feature": "distance_km", "label": "Distance", "value": "2,310 km", "contribution": 0.2, "direction": "increases risk"},
        {"feature": "seller_hist_late_rate", "label": "Seller late rate", "value": "31.0%", "contribution": 0.1, "direction": "increases risk"},
        {"feature": "approval_delay_hours", "label": "Approval delay", "value": "0.3", "contribution": -0.01, "direction": "decreases risk"},
    ],
}


def reply(obj):
    return lambda url, payload, headers, timeout: {"choices": [{"message": {"content": json.dumps(obj)}}]}


def good_body():
    ev = build_order_evidence(EXPL)
    return {"summary": "High predicted delivery risk at 82.1% versus an 8.8% baseline.",
            "key_factors": [{"feature": "distance_km", "explanation": "A 2,310 km route is associated with higher predicted risk"}],
            "recommended_actions": [ev["approved_actions"][0]], "caveat": "probabilistic"}


def test_valid_llm_output_is_used():
    r = explain_order(EXPL, LLMClient(transport=reply(good_body())))
    assert r["source"].startswith("llm:")
    assert r["late_probability"] == EXPL["late_probability"]
    assert r["caveat"] == CAVEAT


@pytest.mark.parametrize("mutate, reason", [
    (lambda b: b.update(recommended_actions=["Call the customer and promise a refund"]), "unapproved action"),
    (lambda b: b.update(key_factors=[{"feature": "weather", "explanation": "rain"}]), "unknown feature"),
    (lambda b: b.update(summary="Risk is 97% because the carrier is overloaded."), "invented number + causal claim"),
    (lambda b: b.update(summary="This order caused problems and is a confirmed delay."), "causal / certainty"),
    (lambda b: b.update(summary="Low risk order, nothing to see."), "contradicts risk category"),
])
def test_invalid_llm_output_falls_back(mutate, reason):
    body = good_body()
    mutate(body)
    r = explain_order(EXPL, LLMClient(transport=reply(body)))
    assert r["source"].startswith("fallback"), reason
    assert r["late_probability"] == EXPL["late_probability"]
    assert "82.1%" in r["summary"]


def test_api_failure_falls_back():
    def boom(*a):
        raise urllib.error.URLError("network down")
    r = explain_order(EXPL, LLMClient(transport=boom))
    assert r["source"].startswith("fallback")


def test_no_key_falls_back(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = explain_order(EXPL, LLMClient(provider="openai"))
    assert r["source"] == "fallback (no LLM configured)"


def test_evidence_has_no_personal_data():
    ev = build_order_evidence(EXPL)
    assert "abc123" not in json.dumps(ev)            # not even the anonymised order id
    keys = set(ev) | {k for f in ev["top_factors"] for k in f}
    assert not {k for k in keys if any(w in k for w in ("customer_id", "unique", "zip", "city", "order_id"))}


def test_schema_restricts_actions_to_approved_list():
    ev = build_order_evidence(EXPL)
    sch = order_schema(ev)
    assert sch["properties"]["recommended_actions"]["items"]["enum"] == ev["approved_actions"]
    assert set(sch["properties"]["key_factors"]["items"]["properties"]["feature"]["enum"]) == {
        "distance_km", "seller_hist_late_rate", "approval_delay_hours"}


def test_grounding_accepts_evidence_numbers():
    ev = build_order_evidence(EXPL)
    assert grounding_problems(good_body(), ev, "High") == []
