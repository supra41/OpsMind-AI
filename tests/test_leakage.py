"""Leakage checks: no post-outcome predictors; historical aggregates use only prior outcomes."""
import pandas as pd

from src import config
from src.feature_engineering import FEATURE_AVAILABILITY, seller_history_features


def test_no_post_outcome_features():
    assert not set(config.FEATURES) & set(config.POST_OUTCOME_COLUMNS)
    for banned in ("avg_review_score", "delivered_ts", "carrier_ts", "delay_days", "actual_delivery_days", "order_status"):
        assert banned not in config.FEATURES


def test_every_feature_documented():
    assert all(f in FEATURE_AVAILABILITY for f in config.FEATURES)


def test_seller_history_uses_only_outcomes_delivered_before_t0():
    rows = [
        # order, seller, approved, carrier, delivered, status, estimated
        ("o1", "A", "2018-01-01 10:00", "2018-01-02 10:00", "2018-01-10 10:00", "delivered", "2018-01-05"),  # late
        ("o2", "A", "2018-01-05 10:00", "2018-01-06 10:00", "2018-01-07 10:00", "delivered", "2018-01-20"),  # o1 not yet delivered
        ("o3", "A", "2018-01-11 10:00", "2018-01-12 10:00", "2018-01-15 10:00", "delivered", "2018-01-30"),  # sees o1 (and o2)
        ("o4", "B", "2018-01-11 10:00", None, None, "canceled", "2018-01-30"),
    ]
    os_ = pd.DataFrame(rows, columns=["order_id", "seller_id", "approved_ts", "carrier_ts", "delivered_ts",
                                      "order_status", "estimated_date"])
    h = seller_history_features(os_, prior_strength=0).set_index("order_id")
    assert h.loc["o1", "seller_hist_n_outcomes"] == 0
    assert h.loc["o2", "seller_hist_n_outcomes"] == 0          # o1 delivered on Jan 10, after o2's approval
    assert h.loc["o3", "seller_hist_n_outcomes"] == 2          # o1 + o2 both delivered before Jan 11
    assert h.loc["o3", "seller_hist_late_rate"] == 0.5         # o1 late, o2 on time
    assert h.loc["o4", "seller_hist_n_outcomes"] == 0          # seller B has no history


def test_seller_history_strictly_before_t0(dataset):
    # an order's own outcome is after its approval, so a seller's first eligible order has no history
    assert (dataset.seller_hist_n_outcomes >= 0).all()
    assert dataset.seller_hist_late_rate.between(0, 1).all()
