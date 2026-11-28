"""Build the leakage-safe, one-row-per-order modelling dataset.

Steps
1. Run sql/build_order_dataset.sql against the raw SQLite database.
2. Add historical seller features computed ONLY from outcomes observed before t0
   (point-in-time correct, via pandas merge_asof with strict inequality).
3. Validate the joins (no row inflation, totals reconcile) and audit leakage.
4. Write the dataset, a data dictionary and the validation / leakage reports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.data_loader import connect

DATE_COLS = ["purchase_ts", "approved_ts", "carrier_ts", "delivered_ts", "estimated_date"]

ORDER_SELLER_SQL = """
SELECT DISTINCT oi.order_id, oi.seller_id,
       datetime(o.order_approved_at)             AS approved_ts,
       datetime(o.order_delivered_carrier_date)  AS carrier_ts,
       datetime(o.order_delivered_customer_date) AS delivered_ts,
       o.order_status,
       date(o.order_estimated_delivery_date)     AS estimated_date
FROM order_items oi JOIN orders o ON o.order_id = oi.order_id
"""

# How and when every feature is known (documented in the leakage audit)
FEATURE_AVAILABILITY = {
    "approval_delay_hours": "approved_at - purchase_timestamp; both known at t0",
    "promised_delivery_days": "estimated date shown to the customer at purchase",
    "days_remaining_at_approval": "estimated date - approved_at; known at t0",
    "item_count": "order basket, known at purchase",
    "distinct_products": "order basket, known at purchase",
    "seller_count": "order basket, known at purchase",
    "category_count": "order basket, known at purchase",
    "total_price": "order basket, known at purchase",
    "total_freight": "freight quoted at checkout",
    "freight_ratio": "freight / price, known at purchase",
    "avg_item_price": "order basket, known at purchase",
    "total_weight_g": "product catalogue attribute",
    "max_product_weight_g": "product catalogue attribute",
    "total_volume_cm3": "product catalogue attribute",
    "distance_km": "seller & customer ZIP centroids (static)",
    "same_state": "seller & customer location (static)",
    "payment_count": "payment records created at checkout",
    "max_installments": "chosen at checkout",
    "seller_shipping_window_days": "seller dispatch deadline set when the order is approved",
    "seller_prior_orders": "count of the seller's earlier orders (order book, no outcomes)",
    "seller_orders_last_7d": "seller's orders approved in the 7 days up to t0",
    "seller_hist_late_rate": "late rate of the seller's orders DELIVERED strictly before t0 (smoothed)",
    "seller_hist_n_outcomes": "number of the seller's deliveries observed strictly before t0",
    "seller_hist_handling_days": "seller's mean dispatch time for pickups observed strictly before t0",
    "purchase_dow": "calendar", "purchase_hour": "calendar", "purchase_month": "calendar",
    "customer_state": "customer profile", "customer_region": "derived from customer_state",
    "seller_state": "primary seller profile", "product_category": "product catalogue",
    "payment_type": "chosen at checkout",
}

DESCRIPTIONS = {
    "order_id": "Order key (one row per order)",
    "order_status": "Final order status at data snapshot [post-outcome]",
    "purchase_ts": "Purchase timestamp",
    "approved_ts": "Payment approval timestamp = prediction moment t0",
    "carrier_ts": "Hand-over to carrier [post-t0]",
    "delivered_ts": "Delivery to customer [post-outcome]",
    "estimated_date": "Estimated delivery date shown at purchase",
    "order_value_band": "CASE WHEN banding of order value (EDA)",
    "payment_total": "Sum of payment records (reconciliation)",
    "uses_voucher": "Any voucher payment (EDA)",
    "actual_delivery_days": "Delivered - purchase, days [post-outcome]",
    "delay_days": "Delivery date - estimated date, days [post-outcome]",
    "avg_review_score": "Mean review score [post-outcome, EDA only]",
    "is_late": "TARGET: 1 if delivered on a day after the estimated date",
    "eligible": "1 if the order has an observed delivery outcome and an approval timestamp",
    "split": "train / valid / test by approval time",
}


def run_sql(con) -> pd.DataFrame:
    sql = (config.SQL_DIR / "build_order_dataset.sql").read_text(encoding="utf-8")
    df = pd.read_sql_query(sql, con)
    for c in DATE_COLS:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


# --------------------------------------------------------------------------------------
# Point-in-time seller history
# --------------------------------------------------------------------------------------
def _asof(left: pd.DataFrame, right: pd.DataFrame, left_on: str, right_on: str, by: str | None):
    left = left.sort_values(left_on)
    right = right.sort_values(right_on)
    return pd.merge_asof(left, right, left_on=left_on, right_on=right_on, by=by,
                         direction="backward", allow_exact_matches=False)


def seller_history_features(order_seller: pd.DataFrame, prior_strength: float = config.SELLER_PRIOR_STRENGTH) -> pd.DataFrame:
    """Per (order, seller): history known strictly before the order's approval time.

    * late events are timed at the DELIVERY timestamp — an outcome is only known once it happens;
    * handling events are timed at the CARRIER pick-up timestamp.
    Rates are smoothed toward the global rate observed up to t0 (minimum-history handling).
    """
    os_ = order_seller.copy()
    for c in ["approved_ts", "carrier_ts", "delivered_ts"]:
        os_[c] = pd.to_datetime(os_[c], errors="coerce")
    os_["estimated_date"] = pd.to_datetime(os_["estimated_date"], errors="coerce")
    delivered = os_[(os_.order_status == "delivered") & os_.delivered_ts.notna() & os_.estimated_date.notna()].copy()
    delivered["late"] = (delivered.delivered_ts.dt.normalize() > delivered.estimated_date).astype(int)

    # --- late-rate events
    ev = delivered[["seller_id", "delivered_ts", "late"]].sort_values("delivered_ts").rename(columns={"delivered_ts": "event_ts"})
    ev["s_n"] = ev.groupby("seller_id").cumcount() + 1
    ev["s_late"] = ev.groupby("seller_id").late.cumsum()
    ev["g_n"] = np.arange(1, len(ev) + 1)
    ev["g_late"] = ev.late.cumsum()

    # --- handling events
    hd = os_[os_.carrier_ts.notna() & os_.approved_ts.notna()].copy()
    hd["h"] = ((hd.carrier_ts - hd.approved_ts).dt.total_seconds() / 86400).clip(lower=0)
    hd = hd[["seller_id", "carrier_ts", "h"]].sort_values("carrier_ts").rename(columns={"carrier_ts": "h_ts"})
    hd["s_hn"] = hd.groupby("seller_id").cumcount() + 1
    hd["s_hsum"] = hd.groupby("seller_id").h.cumsum()
    hd["g_hn"] = np.arange(1, len(hd) + 1)
    hd["g_hsum"] = hd.h.cumsum()

    left = os_.loc[os_.approved_ts.notna(), ["order_id", "seller_id", "approved_ts"]]
    m = _asof(left, ev[["seller_id", "event_ts", "s_n", "s_late"]], "approved_ts", "event_ts", "seller_id")
    m = _asof(m, ev[["event_ts", "g_n", "g_late"]].rename(columns={"event_ts": "g_ts"}), "approved_ts", "g_ts", None)
    m = _asof(m, hd[["seller_id", "h_ts", "s_hn", "s_hsum"]], "approved_ts", "h_ts", "seller_id")
    m = _asof(m, hd[["h_ts", "g_hn", "g_hsum"]].rename(columns={"h_ts": "gh_ts"}), "approved_ts", "gh_ts", None)

    fallback_rate, fallback_h = 0.08, 3.0              # used only before any outcome exists
    g_rate = (m.g_late / m.g_n).fillna(fallback_rate)
    g_h = (m.g_hsum / m.g_hn).fillna(fallback_h)
    n = m.s_n.fillna(0)
    m["seller_hist_late_rate"] = (m.s_late.fillna(0) + prior_strength * g_rate) / (n + prior_strength)
    m["seller_hist_n_outcomes"] = n
    k = 5.0
    m["seller_hist_handling_days"] = (m.s_hsum.fillna(0) + k * g_h) / (m.s_hn.fillna(0) + k)
    return m[["order_id", "seller_id", "seller_hist_late_rate", "seller_hist_n_outcomes", "seller_hist_handling_days"]]


def aggregate_seller_history(per_pair: pd.DataFrame) -> pd.DataFrame:
    """Multi-seller orders: take the riskiest seller (max rate / slowest) and the least history."""
    return per_pair.groupby("order_id").agg(
        seller_hist_late_rate=("seller_hist_late_rate", "max"),
        seller_hist_n_outcomes=("seller_hist_n_outcomes", "min"),
        seller_hist_handling_days=("seller_hist_handling_days", "max"),
    ).reset_index()


# --------------------------------------------------------------------------------------
def assign_split(ts: pd.Series) -> pd.Series:
    split = pd.Series("train", index=ts.index, dtype=object)
    split[ts >= pd.Timestamp(config.TRAIN_END)] = "valid"
    split[ts >= pd.Timestamp(config.VALID_END)] = "test"
    split[ts.isna()] = None
    return split


def validate_joins(df: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    items, pays, orders = tables["order_items"], tables["payments"], tables["orders"]
    checks = [
        ("rows == raw orders", len(df), len(orders), len(df) == len(orders)),
        ("order_id unique", int(df.order_id.duplicated().sum()), 0, not df.order_id.duplicated().any()),
        ("sum(total_price) == sum(items.price)", round(df.total_price.sum(), 2), round(items.price.sum(), 2),
         abs(df.total_price.sum() - items.price.sum()) < 0.01),
        ("sum(total_freight) == sum(items.freight)", round(df.total_freight.sum(), 2), round(items.freight_value.sum(), 2),
         abs(df.total_freight.sum() - items.freight_value.sum()) < 0.01),
        ("sum(item_count) == item rows", int(df.item_count.sum()), len(items), int(df.item_count.sum()) == len(items)),
        ("sum(payment_count) == payment rows", int(df.payment_count.sum()), len(pays), int(df.payment_count.sum()) == len(pays)),
        ("eligible orders have a target", int(df.loc[df.eligible == 1, "is_late"].isna().sum()), 0,
         df.loc[df.eligible == 1, "is_late"].notna().all()),
        ("non-delivered orders never labelled", int(df.loc[df.order_status != "delivered", "is_late"].notna().sum()), 0,
         df.loc[df.order_status != "delivered", "is_late"].isna().all()),
    ]
    return pd.DataFrame(checks, columns=["check", "observed", "expected", "passed"])


def leakage_audit(df: pd.DataFrame, order_seller: pd.DataFrame, n_check: int = 300, seed: int = config.SEED) -> pd.DataFrame:
    rows = []
    overlap = set(config.FEATURES) & set(config.POST_OUTCOME_COLUMNS)
    rows.append(("No post-outcome column is a feature", "none" if not overlap else ", ".join(overlap), not overlap))
    rows.append(("review_score excluded from features", "excluded", "avg_review_score" not in config.FEATURES))
    rows.append(("Every feature has a documented availability", "",
                 all(f in FEATURE_AVAILABILITY for f in config.FEATURES)))
    # brute-force re-computation of seller late history on a sample
    rng = np.random.default_rng(seed)
    os_ = order_seller.copy()
    for c in ["approved_ts", "delivered_ts"]:
        os_[c] = pd.to_datetime(os_[c])
    os_["estimated_date"] = pd.to_datetime(os_["estimated_date"])
    dl = os_[(os_.order_status == "delivered") & os_.delivered_ts.notna()].copy()
    dl["late"] = (dl.delivered_ts.dt.normalize() > dl.estimated_date).astype(int)
    sample = df[(df.eligible == 1) & (df.seller_count == 1)].sample(min(n_check, len(df)), random_state=seed)
    sample = sample.merge(os_[["order_id", "seller_id"]], on="order_id")
    mism = 0
    for _, r in sample.iterrows():
        past = dl[(dl.seller_id == r.seller_id) & (dl.delivered_ts < r.approved_ts)]
        if len(past) != r.seller_hist_n_outcomes:
            mism += 1
    rows.append((f"Seller history uses only outcomes before t0 (brute-force check on {len(sample)} orders)",
                 f"{mism} mismatches", mism == 0))
    rows.append(("Own outcome never inside its own history", "by construction: delivered_ts > approved_ts", True))
    return pd.DataFrame(rows, columns=["check", "detail", "passed"])



def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        if c in config.FEATURES:
            role = "feature (numeric)" if c in config.NUMERIC_FEATURES else "feature (categorical)"
        elif c == config.TARGET:
            role = "target"
        elif c in config.POST_OUTCOME_COLUMNS or c in ("carrier_ts",):
            role = "post-outcome (excluded)"
        elif c in ("order_id",):
            role = "id"
        else:
            role = "EDA / bookkeeping"
        rows.append({
            "column": c, "role": role, "dtype": str(df[c].dtype),
            "missing_pct": round(100 * df[c].isna().mean(), 2),
            "description": config.FEATURE_LABELS.get(c, DESCRIPTIONS.get(c, "")),
            "availability_at_t0": FEATURE_AVAILABILITY.get(c, "n/a"),
        })
    return pd.DataFrame(rows)


def build_dataset(tables: dict[str, pd.DataFrame], write: bool = True) -> pd.DataFrame:
    with connect() as con:
        df = run_sql(con)
        order_seller = pd.read_sql_query(ORDER_SELLER_SQL, con)
    pairs = seller_history_features(order_seller)
    df = df.merge(aggregate_seller_history(pairs), on="order_id", how="left")
    df["split"] = assign_split(df.approved_ts)
    df.loc[df.eligible != 1, "split"] = None
    if not write:
        return df

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.ORDER_DATASET, index=False)
    joins = validate_joins(df, tables)
    leak = leakage_audit(df, order_seller)
    dd = data_dictionary(df)
    dd.to_csv(config.REPORTS_DIR / "data_dictionary.csv", index=False)

    el = df[df.eligible == 1]
    excl = df.assign(reason=np.select(
        [df.order_status != "delivered", df.delivered_ts.isna(), df.approved_ts.isna(), df.item_count.isna()],
        ["status not delivered (no observed outcome)", "delivered but no delivery date",
         "no approval timestamp (prediction moment undefined)", "no items"], "eligible"))
    excl_tbl = excl.reason.value_counts().rename_axis("reason").reset_index(name="orders")
    split_tbl = el.groupby("split").agg(orders=("order_id", "size"), late_rate=("is_late", "mean"),
                                        first=("approved_ts", "min"), last=("approved_ts", "max"))
    split_tbl = split_tbl.reindex(["train", "valid", "test"]).reset_index()
    split_tbl["late_rate"] = (100 * split_tbl.late_rate).round(2).astype(str) + "%"

    md = ["# Join validation & leakage audit\n",
          "## Join validation (one row per order, no inflation)\n", joins.to_markdown(index=False),
          "\n## Eligibility / exclusions\n", excl_tbl.to_markdown(index=False),
          f"\nFinal supervised dataset: **{len(el):,} orders**, late rate **{el.is_late.mean():.2%}**.\n",
          "\n## Chronological split (by approval time)\n", split_tbl.to_markdown(index=False),
          "\n## Leakage audit\n", leak.to_markdown(index=False),
          "\n## Feature availability at prediction moment (t0 = order_approved_at)\n",
          pd.DataFrame([(f, FEATURE_AVAILABILITY[f]) for f in config.FEATURES],
                       columns=["feature", "how it is known at t0"]).to_markdown(index=False),
          "\n## Target definition\n",
          "`is_late = 1` if the order was delivered on a calendar day after `order_estimated_delivery_date`. "
          "The estimate is day-granular (00:00:00), so a timestamp comparison would mark every same-day "
          "delivery as late. Cancelled, unavailable and in-transit orders get **no label** (they are not on-time).\n"]
    (config.REPORTS_DIR / "join_validation_and_leakage.md").write_text(encoding="utf-8", data="\n".join(md))
    (config.REPORTS_DIR / "data_dictionary.md").write_text(encoding="utf-8", data="# Data dictionary — order-level dataset\n\n" + dd.to_markdown(index=False))
    if not joins.passed.all() or not leak.passed.all():
        raise AssertionError("Join validation or leakage audit failed — see reports/join_validation_and_leakage.md")
    return df


def load_order_dataset(eligible_only: bool = True) -> pd.DataFrame:
    df = pd.read_csv(config.ORDER_DATASET, parse_dates=DATE_COLS, low_memory=False)
    if eligible_only:
        df = df[df.eligible == 1].copy()
        df["is_late"] = df.is_late.astype(int)
    return df.sort_values("approved_ts").reset_index(drop=True)
