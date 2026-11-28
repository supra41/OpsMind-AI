"""OpsMind Assistant — the LLM is a COMMUNICATION layer.

* Predictions come from the model and the application store; the LLM never creates or changes them.
* The LLM sees only structured evidence (probability, SHAP contributors, approved actions) — no customer
  IDs, cities or ZIP codes.
* Every response is validated: JSON schema (features and actions restricted to the evidence lists), a
  number-grounding check, and banned causal / unsupported claims. Invalid output -> one retry -> fallback.
* With no API key (or any API error) a deterministic template answer is returned.

Providers (OpenAI-compatible chat-completions endpoint, called with the standard library):
    OPSMIND_LLM_PROVIDER = openai | gemini | groq | ollama | none   (default: openai)
    OPSMIND_LLM_MODEL    = override the default model name
    OPENAI_API_KEY / GEMINI_API_KEY / GROQ_API_KEY                  (ollama needs no key)
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

import jsonschema
import pandas as pd

from src import config

PROVIDERS = {
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY", "model": "gpt-4o-mini"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "key_env": "GEMINI_API_KEY",
               "model": "gemini-2.0-flash"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY", "model": "llama-3.3-70b-versatile"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None, "model": "llama3.1:8b"},
}

CAVEAT = ("Prediction is probabilistic, not a confirmed delay. Factors are model attributions (SHAP), "
          "not proven causes.")

# Approved operational actions, keyed by the feature that raises risk
ACTION_RULES = {
    "seller_hist_handling_days": "Check the seller's dispatch readiness for this order",
    "seller_hist_late_rate": "Review the seller's recent fulfilment performance",
    "seller_orders_last_7d": "Check the seller's current order backlog",
    "seller_prior_orders": "Check the seller's current order backlog",
    "seller_hist_n_outcomes": "Review the seller's recent fulfilment performance",
    "seller_shipping_window_days": "Check the seller's dispatch readiness for this order",
    "distance_km": "Confirm carrier capacity for the long-distance route",
    "same_state": "Confirm carrier capacity for the long-distance route",
    "days_remaining_at_approval": "Check whether the promised delivery window is achievable",
    "promised_delivery_days": "Check whether the promised delivery window is achievable",
    "approval_delay_hours": "Prioritise dispatch to recover time lost before payment approval",
    "customer_state": "Monitor last-mile performance for the destination region",
    "customer_region": "Monitor last-mile performance for the destination region",
    "purchase_month": "Monitor peak-season network backlog",
    "purchase_dow": "Monitor peak-season network backlog",
    "total_weight_g": "Verify handling arrangements for heavy or bulky items",
    "max_product_weight_g": "Verify handling arrangements for heavy or bulky items",
    "total_volume_cm3": "Verify handling arrangements for heavy or bulky items",
    "item_count": "Coordinate consolidation of multi-item or multi-seller orders",
    "seller_count": "Coordinate consolidation of multi-item or multi-seller orders",
    "distinct_products": "Coordinate consolidation of multi-item or multi-seller orders",
    "category_count": "Coordinate consolidation of multi-item or multi-seller orders",
    "total_freight": "Verify the shipping option matches the route",
    "freight_ratio": "Verify the shipping option matches the route",
}
GENERIC_ACTIONS = ["Add the order to the manual review queue", "Monitor the order until carrier hand-over"]
QUEUE_ACTIONS = [
    "Prioritise review of the highest-probability orders first",
    "Review sellers that appear repeatedly in the queue",
    "Monitor last-mile performance for the most frequent destination states",
    "Check whether promised delivery windows are achievable for long-distance orders",
    "Re-cut the queue daily to the team's review capacity",
]

BANNED = [
    (r"\bcaus(e|ed|es|ing)\b", "causal language"),
    (r"\bbecause of\b", "causal language"),
    (r"\bdue to\b", "causal language"),
    (r"\bcarrier (status|is|was|has)\b", "claims about carrier status"),
    (r"\bseller (is|was) (negligent|unreliable|at fault|lazy)\b", "claims about seller conduct"),
    (r"\b(will|is going to) (definitely|certainly|surely) be late\b", "certainty about the outcome"),
    (r"\bconfirmed (delay|late)\b", "certainty about the outcome"),
    (r"\b(tracking|in transit|out for delivery|stuck)\b", "unsupported operational facts"),
]

SYSTEM_PROMPT = """You are OpsMind Assistant, a communication layer for an e-commerce delivery-risk model.
Rules — follow all of them:
1. Use ONLY the evidence JSON provided. Do not add facts about carriers, sellers, customers, tracking or weather.
2. Never state a probability or number that is not in the evidence. Do not re-estimate the risk.
3. Model factors are attributions, not causes: write "is associated with higher predicted risk",
   never "caused", "because of" or "due to".
4. Pick features ONLY from evidence.allowed_features and actions ONLY (verbatim) from evidence.approved_actions.
5. Reply with a single JSON object matching the requested schema and nothing else."""


# --------------------------------------------------------------------------------------
# Environment / client
# --------------------------------------------------------------------------------------
def load_dotenv(path=config.ROOT / ".env"):
    """Minimal .env loader (KEY=VALUE lines); does not override variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class LLMClient:
    provider: str = "openai"
    model: str | None = None
    timeout: int = 25
    transport: Callable[[str, dict, dict, int], dict] | None = None   # injectable for tests
    last_error: str | None = field(default=None, init=False)

    @classmethod
    def from_env(cls) -> "LLMClient":
        load_dotenv()
        return cls(provider=os.getenv("OPSMIND_LLM_PROVIDER", "openai").lower(), model=os.getenv("OPSMIND_LLM_MODEL"))

    @property
    def spec(self) -> dict | None:
        return PROVIDERS.get(self.provider)

    @property
    def available(self) -> bool:
        if self.transport is not None:
            return True
        if self.spec is None:
            return False
        return self.spec["key_env"] is None or bool(os.getenv(self.spec["key_env"]))

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model or (self.spec or {}).get('model', '?')}"

    def _http(self, url: str, payload: dict, headers: dict, timeout: int) -> dict:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())

    def chat_json(self, system: str, user: str) -> dict:
        spec = self.spec or {"base_url": "", "key_env": None, "model": self.model}
        headers = {"Content-Type": "application/json"}
        if spec.get("key_env"):
            headers["Authorization"] = f"Bearer {os.getenv(spec['key_env'], '')}"
        payload = {"model": self.model or spec["model"], "temperature": 0.1,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   "response_format": {"type": "json_object"}}
        send = self.transport or self._http
        url = spec["base_url"].rstrip("/") + "/chat/completions"
        try:
            data = send(url, payload, headers, self.timeout)
        except urllib.error.HTTPError as e:
            if e.code == 400:                      # some providers reject response_format -> retry without
                payload.pop("response_format")
                data = send(url, payload, headers, self.timeout)
            else:
                raise
        text = data["choices"][0]["message"]["content"]
        text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
        return json.loads(text)


# --------------------------------------------------------------------------------------
# Evidence + validation
# --------------------------------------------------------------------------------------
def build_order_evidence(expl: dict) -> dict:
    """Structured, PII-free evidence for one order (no order id, customer, city or ZIP)."""
    factors = expl["top_factors"][:6]
    allowed = [f["feature"] for f in factors]
    actions = []
    for f in factors:
        a = ACTION_RULES.get(f["feature"])
        if f["direction"] == "increases risk" and a and a not in actions:
            actions.append(a)
    actions += [a for a in GENERIC_ACTIONS if a not in actions]
    return {
        "late_probability_pct": round(100 * expl["late_probability"], 1),
        "risk_category": expl["risk_category"],
        "baseline_probability_pct": round(100 * expl["baseline_probability"], 1),
        "top_factors": [{"feature": f["feature"], "label": f["label"], "value": f["value"], "direction": f["direction"]}
                        for f in factors],
        "allowed_features": allowed,
        "approved_actions": actions,
    }


def order_schema(evidence: dict) -> dict:
    return {
        "type": "object", "additionalProperties": False,
        "required": ["summary", "key_factors", "recommended_actions"],
        "properties": {
            "summary": {"type": "string", "minLength": 10, "maxLength": 450},
            "key_factors": {"type": "array", "minItems": 1, "maxItems": 5, "items": {
                "type": "object", "additionalProperties": False, "required": ["feature", "explanation"],
                "properties": {"feature": {"type": "string", "enum": evidence["allowed_features"]},
                               "explanation": {"type": "string", "minLength": 3, "maxLength": 220}}}},
            "recommended_actions": {"type": "array", "minItems": 1, "maxItems": 4,
                                    "items": {"type": "string", "enum": evidence["approved_actions"]}},
            "caveat": {"type": "string", "maxLength": 300},
        },
    }


QUEUE_SCHEMA_BASE = {
    "type": "object", "additionalProperties": False, "required": ["summary", "highlights", "recommended_actions"],
    "properties": {
        "summary": {"type": "string", "minLength": 10, "maxLength": 500},
        "highlights": {"type": "array", "maxItems": 5, "items": {"type": "string", "maxLength": 220}},
        "recommended_actions": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string", "enum": QUEUE_ACTIONS}},
        "caveat": {"type": "string", "maxLength": 300},
    },
}

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _evidence_numbers(evidence) -> set[float]:
    found = set()
    for m in _NUM.findall(json.dumps(evidence, ensure_ascii=False)):
        try:
            v = float(m.replace(",", ""))
        except ValueError:
            continue
        found.update({v, round(v), round(v, 1)})
        if 0 < v <= 1:
            found.update({round(100 * v), round(100 * v, 1)})
    return found


def grounding_problems(output: dict, evidence: dict, expected_category: str | None = None) -> list[str]:
    """Return a list of validation problems (empty list = grounded)."""
    problems = []
    texts = [output.get("summary", "")] + [k.get("explanation", "") if isinstance(k, dict) else str(k)
                                           for k in output.get("key_factors", output.get("highlights", []))]
    allowed = _evidence_numbers(evidence) | {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0}
    for t in texts:
        for pat, why in BANNED:
            if re.search(pat, t, flags=re.I):
                problems.append(f"{why}: '{re.search(pat, t, flags=re.I).group(0)}'")
        for m in _NUM.findall(t):
            v = float(m.replace(",", ""))
            if not any(abs(v - a) <= max(0.051, 0.005 * abs(a)) for a in allowed):
                problems.append(f"ungrounded number: {m}")
    if expected_category:
        for cat in ("high", "medium", "low"):
            if re.search(rf"\b{cat}(\s|-)?risk\b", output.get("summary", ""), re.I) and cat != expected_category.lower():
                problems.append(f"risk category contradicts model ({expected_category})")
    return problems


def _validated(client: LLMClient, user_prompt: str, schema: dict, evidence: dict, category: str | None):
    """Call the LLM, validate, retry once with the errors, else raise."""
    errors = None
    for attempt in range(2):
        prompt = user_prompt if errors is None else (
            user_prompt + "\n\nYour previous reply was rejected for: " + "; ".join(errors[:5]) + ". Fix it.")
        out = client.chat_json(SYSTEM_PROMPT, prompt)
        try:
            jsonschema.validate(out, schema)
            errors = grounding_problems(out, evidence, category)
        except jsonschema.ValidationError as e:
            errors = [f"schema: {e.message[:160]}"]
        if not errors:
            return out
    raise ValueError("; ".join(errors))


# --------------------------------------------------------------------------------------
# Order explanations
# --------------------------------------------------------------------------------------
def fallback_order_summary(expl: dict) -> dict:
    ev = build_order_evidence(expl)
    up = [f for f in ev["top_factors"] if f["direction"] == "increases risk"][:3] or ev["top_factors"][:3]
    actions = [a for a in ev["approved_actions"] if a not in GENERIC_ACTIONS][:2]
    if expl["risk_category"] == "High":
        actions.insert(0, GENERIC_ACTIONS[0])
    actions = actions or [GENERIC_ACTIONS[1]]
    return {
        "summary": (f"{expl['risk_category']} predicted delivery risk: {ev['late_probability_pct']}% probability of "
                    f"arriving after the promised date (baseline {ev['baseline_probability_pct']}%)."),
        "key_factors": [{"feature": f["feature"], "explanation": f"{f['label']} = {f['value']} ({f['direction']})"} for f in up],
        "recommended_actions": actions,
    }


def explain_order(expl: dict, client: LLMClient | None = None) -> dict:
    """Readable summary for one order. Model fields are copied from `expl`, never from the LLM."""
    client = client or LLMClient.from_env()
    evidence = build_order_evidence(expl)
    source = "fallback (no LLM configured)"
    body = None
    if client.available:
        user = ("Write an operations summary for this order.\nSchema: {summary: str, key_factors: [{feature, explanation}],"
                " recommended_actions: [str], caveat: str}\nEvidence:\n" + json.dumps(evidence, indent=1))
        try:
            body = _validated(client, user, order_schema(evidence), evidence, expl["risk_category"])
            source = f"llm:{client.label}"
        except Exception as e:  # network error, invalid JSON, failed validation ...
            client.last_error = str(e)[:300]
            source = f"fallback (LLM output rejected or unavailable: {client.last_error[:120]})"
    body = body or fallback_order_summary(expl)
    labels = {f["feature"]: f for f in evidence["top_factors"]}
    return {
        "order_id": expl.get("order_id"),
        "late_probability": expl["late_probability"],          # from the model, untouched
        "risk_category": expl["risk_category"],                # from the model, untouched
        "model_version": expl.get("model_version"),
        "summary": body["summary"],
        "key_factors": [f"{labels[k['feature']]['label']} ({labels[k['feature']]['value']}): {k['explanation']}"
                        if not k["explanation"].startswith(labels[k["feature"]]["label"]) else k["explanation"]
                        for k in body["key_factors"]],
        "recommended_actions": body["recommended_actions"],
        "caveat": CAVEAT,
        "source": source,
    }


# --------------------------------------------------------------------------------------
# Store access (questions about predictions are answered from data, not by the LLM)
# --------------------------------------------------------------------------------------
class OpsStore:
    def __init__(self, path=config.APP_DB):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run `python run_pipeline.py` first.")
        self.path = path

    def query(self, sql: str, params=()) -> pd.DataFrame:
        with sqlite3.connect(self.path) as con:
            return pd.read_sql_query(sql, con, params=params)

    def card(self) -> dict:
        return json.loads(self.query("SELECT card_json FROM model_card").card_json.iloc[0])

    def find_order(self, ref: str) -> pd.DataFrame:
        return self.query("SELECT * FROM predictions WHERE order_id LIKE ? LIMIT 2", (ref.lower() + "%",))

    def explanation(self, order_id: str) -> dict | None:
        r = self.query("SELECT explanation_json FROM explanations WHERE order_id = ?", (order_id,))
        return json.loads(r.explanation_json.iloc[0]) if len(r) else None

    def top_risk(self, n=10, split="test", state=None, category=None) -> pd.DataFrame:
        sql = ("SELECT order_id, approved_ts, customer_state, seller_state, product_category, "
               "ROUND(late_probability, 4) AS late_probability, risk_category FROM predictions WHERE split = ?")
        params: list = [split]
        if state:
            sql += " AND customer_state = ?"; params.append(state)
        if category:
            sql += " AND product_category LIKE ?"; params.append(f"%{category}%")
        return self.query(sql + " ORDER BY late_probability DESC LIMIT ?", (*params, int(n)))

    def queue_stats(self, split="test") -> dict:
        q = self.query("SELECT * FROM predictions WHERE split = ? AND risk_category = 'High'", (split,))
        allp = self.query("SELECT COUNT(*) n FROM predictions WHERE split = ?", (split,)).n.iloc[0]
        ex = self.query("SELECT e.explanation_json FROM explanations e JOIN predictions p USING(order_id) "
                        "WHERE p.split = ? AND p.risk_category = 'High'", (split,))
        factor_counts: dict[str, int] = {}
        for js in ex.explanation_json:
            for f in json.loads(js)["top_factors"][:3]:
                if f["direction"] == "increases risk":
                    factor_counts[f["label"]] = factor_counts.get(f["label"], 0) + 1
        top_f = sorted(factor_counts.items(), key=lambda x: -x[1])[:5]
        return {
            "period": f"{q.approved_ts.min()[:10]} to {q.approved_ts.max()[:10]}" if len(q) else "",
            "orders_in_period": int(allp), "high_risk_orders": int(len(q)),
            "high_risk_share_pct": round(100 * len(q) / max(allp, 1), 1),
            "mean_probability_pct": round(100 * q.late_probability.mean(), 1) if len(q) else 0,
            "top_customer_states": q.customer_state.value_counts().head(5).to_dict(),
            "top_categories": q.product_category.value_counts().head(5).to_dict(),
            "top_seller_states": q.seller_state.value_counts().head(3).to_dict(),
            "most_frequent_risk_factors": dict(top_f),
            "observed_late_rate_in_queue_pct": round(100 * q.is_late.mean(), 1) if len(q) else 0,
        }


def fallback_queue_summary(stats: dict) -> dict:
    st = ", ".join(f"{k} ({v})" for k, v in list(stats["top_customer_states"].items())[:3])
    fac = ", ".join(list(stats["most_frequent_risk_factors"])[:3])
    return {
        "summary": (f"The high-risk queue holds {stats['high_risk_orders']:,} of {stats['orders_in_period']:,} orders "
                    f"({stats['high_risk_share_pct']}%) for {stats['period']}, with a mean predicted late probability "
                    f"of {stats['mean_probability_pct']}%."),
        "highlights": [f"Most frequent destination states: {st}.", f"Most frequent risk-raising model factors: {fac}."],
        "recommended_actions": QUEUE_ACTIONS[:3],
    }


def summarize_queue(store: OpsStore, client: LLMClient | None = None, split="test") -> dict:
    client = client or LLMClient.from_env()
    stats = store.queue_stats(split)
    body, source = None, "fallback (no LLM configured)"
    if client.available:
        user = ("Summarise this high-risk review queue for an operations lead.\nSchema: {summary: str, highlights: [str],"
                " recommended_actions: [str from approved_actions], caveat: str}\nEvidence:\n"
                + json.dumps({"queue_statistics": stats, "approved_actions": QUEUE_ACTIONS}, indent=1))
        try:
            body = _validated(client, user, QUEUE_SCHEMA_BASE, stats, None)
            source = f"llm:{client.label}"
        except Exception as e:
            source = f"fallback (LLM output rejected or unavailable: {str(e)[:120]})"
    body = body or fallback_queue_summary(stats)
    return {**body, "caveat": CAVEAT, "source": source, "statistics": stats}


# --------------------------------------------------------------------------------------
# Question router
# --------------------------------------------------------------------------------------
STATES = {"AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA", "PB", "PR", "PE", "PI",
          "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO"}


@dataclass
class Answer:
    text: str
    table: pd.DataFrame | None = None
    payload: dict | None = None
    source: str = "store"


class OpsAssistant:
    def __init__(self, store: OpsStore | None = None, client: LLMClient | None = None,
                 live_explainer: Callable[[str], dict | None] | None = None):
        self.store = store or OpsStore()
        self.client = client or LLMClient.from_env()
        self.live_explainer = live_explainer

    def order_explanation(self, order_id: str) -> dict | None:
        return self.store.explanation(order_id) or (self.live_explainer(order_id) if self.live_explainer else None)

    def ask(self, question: str) -> Answer:
        q = question.strip()
        ql = q.lower()
        oid = re.search(r"\b[0-9a-f]{8,32}\b", ql)
        if oid:
            match = self.store.find_order(oid.group(0))
            if match.empty:
                return Answer(f"I couldn't find an eligible order starting with `{oid.group(0)}` in the prediction store.")
            if len(match) > 1:
                return Answer("That ID prefix matches more than one order — please paste more characters.", match)
            expl = self.order_explanation(match.order_id.iloc[0])
            if expl is None:
                r = match.iloc[0]
                return Answer(f"Order `{r.order_id}`: predicted late probability **{r.late_probability:.1%}** "
                              f"({r.risk_category}). No explanation is stored for it; open it on the Order Analysis page.")
            res = explain_order(expl, self.client)
            return Answer(_render_order(res), payload=res, source=res["source"])

        if any(w in ql for w in ("highest", "riskiest", "top ", "most risk", "most likely", "worst")) and "factor" not in ql:
            n = int(m.group(1)) if (m := re.search(r"\b(\d{1,3})\b", ql)) else 10
            state = next((s for s in STATES if re.search(rf"\b{s.lower()}\b", ql)), None)
            tbl = self.store.top_risk(min(n, 100), state=state)
            where = f" in {state}" if state else ""
            return Answer(f"The {len(tbl)} highest predicted-risk orders{where} in the test period "
                          "(retrieved from the prediction store):", tbl)

        if "summar" in ql or "queue" in ql:
            res = summarize_queue(self.store, self.client)
            return Answer(_render_queue(res), payload=res, source=res["source"])

        if any(w in ql for w in ("factor", "feature", "driver", "important", "contribut", "shap")):
            gi = self.store.query("SELECT label, ROUND(mean_abs_shap, 4) AS mean_abs_shap, ROUND(share_pct, 1) AS share_pct "
                                  "FROM global_importance ORDER BY mean_abs_shap DESC LIMIT 10")
            return Answer("Across the test period, these features carry the most weight in the model's predictions "
                          "(mean |SHAP|). They are model attributions, not causes:", gi)

        if any(w in ql for w in ("accura", "perform", "precision", "recall", "auc", "how good", "metric", "model")):
            c = self.store.card()
            t = c["test_metrics"]
            return Answer(
                f"**{c['model_name']}** ({c['model_version']}), selected on validation PR-AUC. On the held-out test period: "
                f"PR-AUC {t['pr_auc']:.3f}, ROC-AUC {t['roc_auc']:.3f}, Brier {t['brier']:.4f}. Reviewing the top "
                f"{config.REVIEW_CAPACITY:.0%} of orders gives precision {t['precision_at_10pct']:.1%} and catches "
                f"{t['recall_at_10pct']:.1%} of late orders (base rate {t['prevalence']:.1%}).")

        return Answer("I answer questions grounded in the model's outputs. Try:\n"
                      "* *Why is order `<id>` high risk?* (paste an order ID or its first 8+ characters)\n"
                      "* *Which orders have the highest predicted risk?* (optionally *in RJ*)\n"
                      "* *Summarize the high-risk review queue.*\n"
                      "* *Which factors contribute most to predictions?*\n"
                      "* *How accurate is the model?*")


def _render_order(r: dict) -> str:
    f = "\n".join(f"* {k}" for k in r["key_factors"])
    a = "\n".join(f"* {x}" for x in r["recommended_actions"])
    return (f"**Order `{r['order_id']}` — {r['risk_category']} risk, p(late) = {r['late_probability']:.1%}**\n\n"
            f"{r['summary']}\n\n**Key model factors**\n{f}\n\n**Suggested checks**\n{a}\n\n_{r['caveat']}_")


def _render_queue(r: dict) -> str:
    h = "\n".join(f"* {x}" for x in r["highlights"])
    a = "\n".join(f"* {x}" for x in r["recommended_actions"])
    return f"{r['summary']}\n\n{h}\n\n**Suggested next steps**\n{a}\n\n_{r['caveat']}_"
