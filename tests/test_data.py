"""Data checks: keys, target validity, no join inflation, chronological split."""
import pandas as pd

from src import config


def test_order_id_unique(full_dataset):
    assert not full_dataset.order_id.duplicated().any()


def test_target_values_valid(dataset):
    assert set(dataset.is_late.unique()) <= {0, 1}
    assert dataset.is_late.notna().all()


def test_unobserved_outcomes_not_labelled_on_time(full_dataset):
    not_delivered = full_dataset[full_dataset.order_status != "delivered"]
    assert not_delivered.is_late.isna().all()
    assert (not_delivered.eligible == 0).all()


def test_eligible_orders_have_prediction_timestamp(dataset):
    assert dataset.approved_ts.notna().all()
    assert dataset.delivered_ts.notna().all()


def test_joins_do_not_inflate_rows(full_dataset):
    orders = pd.read_csv(config.DATA_RAW / "olist_orders_dataset.csv", usecols=["order_id"])
    items = pd.read_csv(config.DATA_RAW / "olist_order_items_dataset.csv", usecols=["price"])
    assert len(full_dataset) == len(orders)
    assert abs(full_dataset.total_price.sum() - items.price.sum()) < 0.01


def test_timestamps_valid(dataset):
    assert (dataset.approved_ts >= dataset.purchase_ts).all()
    assert (dataset.delivered_ts >= dataset.purchase_ts).all()


def test_split_is_chronological(dataset):
    tr, va, te = (dataset[dataset.split == s].approved_ts for s in ("train", "valid", "test"))
    assert tr.max() < va.min() and va.max() < te.min()
    assert len(tr) > len(va) > 0 and len(te) > 0
