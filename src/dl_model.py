"""Deep-learning benchmark: a small feed-forward network on the same task and chronological split.

Architecture (blueprint §6): input -> 128 ReLU -> 64 ReLU + dropout -> 1 logit.
Loss BCEWithLogitsLoss, Adam, early stopping on validation loss, fixed seeds.

If PyTorch is not installed, an equivalent scikit-learn MLP (same layer sizes, Adam, epoch-level
early stopping on the same validation loss; L2 penalty instead of dropout) is trained so the
comparison still runs. The backend that produced the numbers is always recorded.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src import config
from src.evaluate import compute_metrics
from src.preprocessing import build_preprocessor, split_frames

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_TORCH = False

CLIP = 5.0  # clip standardised inputs: heavy-tailed prices/weights destabilise MLP training


def _prep(splits):
    pre = build_preprocessor(scale=True)
    Xtr = np.clip(pre.fit_transform(splits["train"][0]), -CLIP, CLIP).astype(np.float32)
    Xva = np.clip(pre.transform(splits["valid"][0]), -CLIP, CLIP).astype(np.float32)
    Xte = np.clip(pre.transform(splits["test"][0]), -CLIP, CLIP).astype(np.float32)
    return pre, Xtr, Xva, Xte


if HAS_TORCH:
    class MLP(nn.Module):
        def __init__(self, n_in: int, dropout: float = 0.2):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_in, 128), nn.ReLU(),
                nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

        def forward(self, x):
            return self.net(x).squeeze(1)


def train_torch(Xtr, ytr, Xva, yva, seed=config.SEED, max_epochs=80, patience=6, batch_size=512,
                lr=1e-3, weight_decay=1e-5, dropout=0.2, use_pos_weight=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = MLP(Xtr.shape[1], dropout)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32))
    # Positive-class weighting changes the probability scale; off by default so probabilities stay calibrated.
    pw = torch.tensor([(1 - ytr.mean()) / ytr.mean()]) if use_pos_weight else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    val_loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    best, best_loss, bad, history = None, np.inf, 0, []
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(val_loss_fn(model(Xv), yv))
        history.append(vl)
        if vl < best_loss - 1e-5:
            best_loss, best, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    model.eval()

    def predict(X):
        with torch.no_grad():
            return torch.sigmoid(model(torch.from_numpy(np.asarray(X, np.float32)))).numpy()
    return model, predict, history


def train_sklearn_mlp(Xtr, ytr, Xva, yva, seed=config.SEED, max_epochs=80, patience=6, batch_size=512):
    from sklearn.neural_network import MLPClassifier
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam", alpha=1e-3,
                        batch_size=batch_size, learning_rate_init=1e-3, random_state=seed, shuffle=True)
    best, best_loss, bad, history = None, np.inf, 0, []
    for epoch in range(max_epochs):
        mlp.partial_fit(Xtr, ytr, classes=np.array([0, 1]))
        vl = log_loss(yva, mlp.predict_proba(Xva)[:, 1], labels=[0, 1])
        history.append(vl)
        if vl < best_loss - 1e-5:
            best_loss, best, bad = vl, copy.deepcopy(mlp), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best, (lambda X: best.predict_proba(X)[:, 1]), history


def run_dl_experiment(df: pd.DataFrame) -> dict:
    splits = split_frames(df)
    ytr, yva, yte = splits["train"][1], splits["valid"][1], splits["test"][1]
    t0 = time.perf_counter()
    pre, Xtr, Xva, Xte = _prep(splits)
    if HAS_TORCH:
        model, predict, hist = train_torch(Xtr, ytr, Xva, yva)
        name, backend = "Neural Net (PyTorch MLP)", f"torch {torch.__version__}"
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), config.MODELS_DIR / "pytorch_mlp.pt")
    else:
        model, predict, hist = train_sklearn_mlp(Xtr, ytr, Xva, yva)
        name, backend = "Neural Net (sklearn MLP fallback)", "scikit-learn MLPClassifier (PyTorch not installed)"
    secs = time.perf_counter() - t0
    pva, pte = predict(Xva), predict(Xte)
    thr = float(np.quantile(pva, 1 - config.REVIEW_CAPACITY))
    return {"name": name, "backend": backend, "epochs": len(hist), "val_loss_history": hist,
            "train_seconds": secs, "threshold": thr, "p_valid": pva, "p_test": pte,
            "valid_metrics": compute_metrics(yva, pva, thr), "test_metrics": compute_metrics(yte, pte, thr),
            "n_inputs": Xtr.shape[1]}


def append_to_reports(dl: dict):
    """Add the DL model to the shared predictions file and comparison table."""
    preds = pd.read_csv(config.REPORTS_DIR / "predictions_valid_test.csv")
    preds.loc[preds.split == "valid", dl["name"]] = dl["p_valid"]
    preds.loc[preds.split == "test", dl["name"]] = dl["p_test"]
    preds.to_csv(config.REPORTS_DIR / "predictions_valid_test.csv", index=False)
    comp = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
    comp = comp[~comp.model.str.startswith("Neural Net")]
    row = {"model": dl["name"], "selected": False, "threshold": dl["threshold"], "cv_pr_auc": np.nan,
           "train_seconds": dl["train_seconds"], "best_params": f'{{"epochs": {dl["epochs"]}, "backend": "{dl["backend"]}"}}',
           **{f"valid_{k}": v for k, v in dl["valid_metrics"].items()},
           **{f"test_{k}": v for k, v in dl["test_metrics"].items()}}
    pd.concat([comp, pd.DataFrame([row])], ignore_index=True).to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
