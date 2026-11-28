"""Global and per-order explanations at the level of the RAW features.

Backends
* `shap.TreeExplainer` (interventional, background sample) when the `shap` package is installed and
  supports the selected model. One-hot / missing-indicator columns are summed back to their raw feature.
* Otherwise a model-agnostic Monte-Carlo Shapley estimator (interventional, antithetic permutations)
  computed directly on raw features through the full pipeline.

SHAP values describe how the MODEL attributes its score — they are not causal effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src import config
from src import viz_style as vs
from src.preprocessing import transformed_to_raw_map
from src.viz_style import plt

try:
    import shap
    HAS_SHAP = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_SHAP = False

FEATURES = config.FEATURES


def format_value(feature: str, v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    if feature in config.CATEGORICAL_FEATURES:
        return str(v)
    v = float(v)
    if feature == "same_state":
        return "yes" if v >= 0.5 else "no"
    if feature == "seller_hist_late_rate":
        return f"{v:.1%}"
    if feature == "freight_ratio":
        return f"{v:.2f}"
    if feature in ("total_price", "total_freight", "avg_item_price"):
        return f"R${v:,.2f}"
    if feature == "distance_km":
        return f"{v:,.0f} km"
    if feature == "purchase_dow":
        return ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][int(v) % 7]
    if feature.endswith("_days") or feature.endswith("_hours"):
        return f"{v:,.1f}"
    return f"{v:,.0f}" if abs(v) >= 10 or v == int(v) else f"{v:,.2f}"


class OrderExplainer:
    def __init__(self, pipeline, background: pd.DataFrame, n_background: int = 100,
                 n_permutations: int = 128, seed: int = config.SEED, force_sampling: bool = False):
        self.pipeline = pipeline
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]
        self.rng = np.random.default_rng(seed)
        self.background = background[FEATURES].sample(min(n_background, len(background)), random_state=seed).reset_index(drop=True)
        self.dtypes = self.background.dtypes
        self.n_perm = n_permutations + (n_permutations % 2)
        self.raw_map = np.array(transformed_to_raw_map(self.prep))
        self.backend, self.units, self._tree = "monte-carlo-shapley", "probability", None
        if HAS_SHAP and not force_sampling:
            try:
                bg_t = self.prep.transform(self.background)
                self._tree = shap.TreeExplainer(self.model, data=bg_t, feature_perturbation="interventional")
                self._tree.shap_values(bg_t[:2])          # smoke test: model supported?
                self.backend = "shap.TreeExplainer"
                self.units = "log-odds" if "Forest" not in type(self.model).__name__ else "probability"
            except Exception:                              # unsupported model -> sampling fallback
                self._tree = None
        self.base_value = float(self.pipeline.predict_proba(self.background)[:, 1].mean())

    # ------------------------------------------------------------------
    def _tree_values(self, X: pd.DataFrame) -> np.ndarray:
        sv = self._tree.shap_values(self.prep.transform(X[FEATURES]))
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        out = np.zeros((len(X), len(FEATURES)))
        for j, f in enumerate(FEATURES):
            out[:, j] = sv[:, self.raw_map == f].sum(axis=1)
        return out

    def _mc_values(self, X: pd.DataFrame, chunk: int = 20) -> np.ndarray:
        F, M = len(FEATURES), self.n_perm
        bg = self.background.to_numpy(object)
        steps = np.arange(F + 1)[:, None]
        out = np.zeros((len(X), F))
        Xo = X[FEATURES].to_numpy(object)
        for start in range(0, len(X), chunk):
            blocks, perms_all = [], []
            for x in Xo[start:start + chunk]:
                half = [self.rng.permutation(F) for _ in range(M // 2)]
                perms = np.array(half + [p[::-1] for p in half])           # antithetic pairs
                Z = bg[self.rng.integers(0, len(bg), M)]
                rank = np.argsort(perms, axis=1)                             # position of each feature
                mask = rank[:, None, :] < steps[None, :, :]                  # (M, F+1, F)
                blocks.append(np.where(mask, x[None, None, :], Z[:, None, :]).reshape(-1, F))
                perms_all.append(perms)
            H = pd.DataFrame(np.vstack(blocks), columns=FEATURES).astype(self.dtypes.to_dict())
            pred = self.pipeline.predict_proba(H)[:, 1].reshape(len(perms_all), M, F + 1)
            diffs = np.diff(pred, axis=2)                                    # (n, M, F)
            for i, perms in enumerate(perms_all):
                phi = np.zeros((M, F))
                np.put_along_axis(phi, perms, diffs[i], axis=1)
                phi = phi.mean(axis=0)
                # Efficiency: contributions must sum to f(x) - E[f(background)]. The Monte-Carlo
                # residual is spread in proportion to |phi| (documented approximation).
                resid = (pred[i, 0, -1] - self.base_value) - phi.sum()
                w = np.abs(phi)
                out[start + i] = phi + resid * (w / w.sum() if w.sum() > 0 else 1 / F)
        return out

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        vals = self._tree_values(X) if self._tree is not None else self._mc_values(X)
        return pd.DataFrame(vals, columns=FEATURES, index=X.index)

    # ------------------------------------------------------------------
    def explain_order(self, row: pd.DataFrame, thresholds: dict, order_id: str | None = None,
                      model_version: str = config.MODEL_VERSION, top_k: int = 6) -> dict:
        """Structured explanation for one order — the evidence handed to the LLM assistant."""
        row = row[FEATURES].iloc[[0]]
        p = float(self.pipeline.predict_proba(row)[0, 1])
        sv = self.shap_values(row).iloc[0]
        order = sv.abs().sort_values(ascending=False).index
        factors = []
        for f in order:
            c = float(sv[f])
            if len(factors) >= top_k or abs(c) < 1e-9:
                break
            factors.append({"feature": f, "label": config.FEATURE_LABELS.get(f, f),
                            "value": format_value(f, row.iloc[0][f]), "contribution": round(c, 5),
                            "direction": "increases risk" if c > 0 else "decreases risk"})
        cat = "High" if p >= thresholds["capacity"] else "Medium" if p >= thresholds["medium"] else "Low"
        return {"order_id": order_id, "model_version": model_version, "late_probability": round(p, 4),
                "risk_category": cat, "baseline_probability": round(self.base_value, 4),
                "explanation_method": self.backend, "contribution_units": self.units, "top_factors": factors}


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
_CMAP = LinearSegmentedColormap.from_list("lowhigh", [vs.DIVERGING[0], "#d9d9d9", vs.DIVERGING[1]])


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name)
    plt.close(fig)
    return f"figures/{name}"


def global_importance(sv: pd.DataFrame) -> pd.DataFrame:
    imp = sv.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": imp.index, "label": [config.FEATURE_LABELS.get(f, f) for f in imp.index],
                         "mean_abs_shap": imp.values, "share_pct": 100 * imp.values / imp.sum()})


def plot_global_bar(sv: pd.DataFrame, units: str, top: int = 15, name="shap_global_importance.png"):
    imp = global_importance(sv).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(imp.label, imp.mean_abs_shap, color=vs.SERIES[0], height=0.65)
    ax.set_xlabel(f"Mean |SHAP value| ({units})")
    ax.set_title("Global feature importance (SHAP)")
    return _save(fig, name)


def plot_beeswarm(sv: pd.DataFrame, X: pd.DataFrame, units: str, top: int = 12, name="shap_summary.png", seed=0):
    rng = np.random.default_rng(seed)
    feats = global_importance(sv).feature.head(top).tolist()[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for i, f in enumerate(feats):
        y = i + rng.uniform(-0.3, 0.3, len(sv))
        if f in config.NUMERIC_FEATURES:
            v = pd.to_numeric(X[f], errors="coerce")
            c = v.rank(pct=True).fillna(0.5)
            ax.scatter(sv[f], y, c=c, cmap=_CMAP, s=7, alpha=0.8, linewidths=0)
        else:
            ax.scatter(sv[f], y, color=vs.NEUTRAL, s=7, alpha=0.6, linewidths=0)
    ax.axvline(0, color=vs.TEXT_2, linewidth=0.8)
    ax.set_yticks(range(len(feats)), [config.FEATURE_LABELS.get(f, f) for f in feats], fontsize=8)
    ax.set_xlabel(f"SHAP value ({units}) — right = pushes risk up")
    ax.set_title("SHAP summary (colour: feature value low→high; grey = categorical)")
    sm = plt.cm.ScalarMappable(cmap=_CMAP)
    cb = fig.colorbar(sm, ax=ax, shrink=0.6, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    return _save(fig, name)


def waterfall_figure(expl: dict):
    f = expl["top_factors"][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(f) + 1.8))
    labels = [f"{x['label']} = {x['value']}" for x in f]
    vals = [x["contribution"] for x in f]
    ax.barh(labels, vals, color=[vs.DIVERGING[1] if v > 0 else vs.DIVERGING[0] for v in vals], height=0.6)
    ax.axvline(0, color=vs.TEXT_2, linewidth=0.8)
    ax.set_xlabel(f"Contribution ({expl['contribution_units']}); orange raises risk, blue lowers it")
    ax.set_title(f"Order {str(expl['order_id'])[:12]}… — p(late) = {expl['late_probability']:.1%} "
                 f"({expl['risk_category']}), baseline {expl['baseline_probability']:.1%}", fontsize=10)
    return fig


def plot_waterfall(expl: dict, name="shap_waterfall_example.png"):
    return _save(waterfall_figure(expl), name)
