import numpy as np

from src import config
from src.explainability import OrderExplainer, format_value


def test_shapley_values_add_up(model, dataset):
    pipeline, card = model
    tr = dataset[dataset.split == "train"]
    ex = OrderExplainer(pipeline, tr, n_background=50, n_permutations=32, force_sampling=True)
    X = dataset[dataset.split == "test"][config.FEATURES].head(8)
    sv = ex.shap_values(X)
    p = pipeline.predict_proba(X)[:, 1]
    assert np.allclose(sv.sum(axis=1).to_numpy(), p - ex.base_value, atol=1e-6)


def test_order_explanation_structure(model, dataset):
    pipeline, card = model
    ex = OrderExplainer(pipeline, dataset[dataset.split == "train"], n_background=50, n_permutations=32)
    row = dataset[dataset.split == "test"].head(1)
    e = ex.explain_order(row, card["thresholds"], order_id=row.order_id.iloc[0])
    assert 0 <= e["late_probability"] <= 1
    assert e["risk_category"] in {"High", "Medium", "Low"}
    assert 1 <= len(e["top_factors"]) <= 6
    assert all(f["feature"] in config.FEATURES for f in e["top_factors"])
    assert all(f["direction"] in {"increases risk", "decreases risk"} for f in e["top_factors"])


def test_format_value():
    assert format_value("distance_km", 2310.4) == "2,310 km"
    assert format_value("seller_hist_late_rate", 0.125) == "12.5%"
    assert format_value("customer_state", "RJ") == "RJ"
    assert format_value("distance_km", float("nan")) == "missing"
