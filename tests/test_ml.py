"""ML checks: preprocessing inside pipeline, unseen categories, probability range, reproducibility,
threshold chosen on validation, operational metrics."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import config
from src.evaluate import choose_thresholds, precision_recall_at_k, risk_category
from src.preprocessing import build_preprocessor, split_frames, transformed_to_raw_map
from src.train import make_pipeline


def test_precision_recall_at_k_toy():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .2])
    prec, rec = precision_recall_at_k(y, p, 0.3)        # top 3 = .9,.8,.7 -> 2 late
    assert prec == 2 / 3 and rec == 2 / 3


def test_constant_scores_give_base_rate():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.1).astype(int)
    prec, _ = precision_recall_at_k(y, np.full(len(y), 0.1), 0.1)
    assert abs(prec - y.mean()) < 0.02


def test_thresholds_from_validation_flag_capacity():
    rng = np.random.default_rng(1)
    p = rng.random(5000)
    y = (rng.random(5000) < p * 0.3).astype(int)
    thr = choose_thresholds(y, p)
    assert abs((p >= thr["capacity"]).mean() - config.REVIEW_CAPACITY) < 0.005
    assert thr["medium"] < thr["capacity"]
    cats = risk_category(p, thr)
    assert set(cats) == {"High", "Medium", "Low"}


def test_unseen_category_and_missing_values(dataset):
    tr = dataset[dataset.split == "train"].head(3000)
    pipe = make_pipeline(LogisticRegression(max_iter=500)).fit(tr[config.FEATURES], tr.is_late)
    x = tr[config.FEATURES].head(2).copy()
    x.loc[x.index[0], "product_category"] = "never_seen_category"
    x.loc[x.index[1], "distance_km"] = np.nan
    p = pipe.predict_proba(x)[:, 1]
    assert np.all((p >= 0) & (p <= 1))


def test_preprocessor_fitted_on_training_only(dataset):
    s = split_frames(dataset)
    pre = build_preprocessor().fit(s["train"][0])
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    train_mean = s["train"][0][config.NUMERIC_FEATURES].median()
    # imputation medians come from the training period, not from validation/test
    imputer = pre.named_transformers_["num"].named_steps["impute"]
    assert np.allclose(imputer.statistics_, train_mean.to_numpy(), equal_nan=True)
    assert scaler.n_samples_seen_ == len(s["train"][0])


def test_raw_feature_map_covers_all_columns(model):
    pipeline, _ = model
    raw = transformed_to_raw_map(pipeline.named_steps["prep"])
    assert set(raw) == set(config.FEATURES)


def test_saved_model_probabilities_in_range(model, dataset):
    pipeline, card = model
    te = dataset[dataset.split == "test"].head(2000)
    p = pipeline.predict_proba(te[config.FEATURES])[:, 1]
    assert np.all((p >= 0) & (p <= 1))
    assert card["selection_rule"].startswith("highest validation")


def test_training_is_reproducible(dataset):
    tr = dataset[dataset.split == "train"].head(4000)
    a = make_pipeline(LogisticRegression(max_iter=500)).fit(tr[config.FEATURES], tr.is_late)
    b = make_pipeline(LogisticRegression(max_iter=500)).fit(tr[config.FEATURES], tr.is_late)
    x = tr[config.FEATURES].head(100)
    assert np.allclose(a.predict_proba(x), b.predict_proba(x))


def test_model_beats_baseline():
    comp = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv").set_index("model")
    sel = comp[comp.selected].iloc[0]
    dummy = comp.loc[[m for m in comp.index if m.startswith("Dummy")][0]]
    assert sel.test_pr_auc > dummy.test_pr_auc
