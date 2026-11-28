"""Exploratory data analysis and statistical testing.

Run on the DEVELOPMENT period only (train + validation). The test period is left
unseen until final evaluation, so hypotheses are not shaped by test data.
Everything here is observational: associations, not causal effects.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src import viz_style as vs
from src.viz_style import plt

FIG = config.FIGURES_DIR


# --------------------------------------------------------------------------------------
# Statistical helpers
# --------------------------------------------------------------------------------------
def wilson_ci(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def cramers_v(table: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, c = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def two_group_numeric(df: pd.DataFrame, col: str, target: str = "is_late") -> dict:
    late = df.loc[df[target] == 1, col].dropna()
    ok = df.loc[df[target] == 0, col].dropna()
    welch = stats.ttest_ind(late, ok, equal_var=False)
    mw = stats.mannwhitneyu(late, ok, alternative="two-sided")
    diff = late.mean() - ok.mean()
    se = np.sqrt(late.var(ddof=1) / len(late) + ok.var(ddof=1) / len(ok))
    # rank-biserial correlation as non-parametric effect size
    rbc = 1 - 2 * mw.statistic / (len(late) * len(ok))
    return {
        "variable": col, "mean_late": late.mean(), "mean_on_time": ok.mean(),
        "median_late": late.median(), "median_on_time": ok.median(),
        "diff_of_means": diff, "diff_ci95": (diff - 1.96 * se, diff + 1.96 * se),
        "welch_t": welch.statistic, "welch_p": welch.pvalue, "cohens_d": cohens_d(late, ok),
        "mannwhitney_p": mw.pvalue, "rank_biserial": -rbc,
    }


def proportion_diff(k1, n1, k2, n2) -> dict:
    p1, p2 = k1 / n1, k2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    pp = (k1 + k2) / (n1 + n2)
    z = (p1 - p2) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    return {"p1": p1, "p2": p2, "diff": p1 - p2, "ci95": (p1 - p2 - 1.96 * se, p1 - p2 + 1.96 * se),
            "z": z, "p_value": 2 * stats.norm.sf(abs(z)), "risk_ratio": p1 / p2}


def logit_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 60, tol: float = 1e-9):
    """Maximum-likelihood logistic regression (Newton/IRLS) with Wald standard errors."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-(X @ beta)))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H + 1e-10 * np.eye(len(beta)), X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    H = X.T @ (X * (p * (1 - p))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    ll = np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    p0 = y.mean()
    ll0 = np.sum(y * np.log(p0) + (1 - y) * np.log(1 - p0))
    return beta, se, {"log_likelihood": ll, "mcfadden_r2": 1 - ll / ll0, "n": len(y)}


def adjusted_logistic(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["distance_per_500km"] = d.distance_km / 500
    d["freight_ratio_x10"] = d.freight_ratio.clip(upper=3) * 10      # per +0.1 of ratio
    d["multi_item"] = (d.item_count > 1).astype(float)
    d["approval_delay_per_24h"] = d.approval_delay_hours / 24
    d["promised_days_per_7d"] = d.promised_delivery_days / 7
    d["seller_late_rate_x10"] = d.seller_hist_late_rate * 10           # per +10 pp
    cols = ["distance_per_500km", "freight_ratio_x10", "multi_item", "approval_delay_per_24h",
            "promised_days_per_7d", "seller_late_rate_x10"]
    regions = pd.get_dummies(d.customer_region, prefix="region", dtype=float).drop(columns="region_Southeast")
    X = pd.concat([d[cols], regions], axis=1)
    mask = X.notna().all(axis=1)
    X, y = X[mask], d.loc[mask, "is_late"].to_numpy(float)
    Xm = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
    beta, se, fit = logit_irls(Xm, y)
    names = ["intercept"] + list(X.columns)
    z = beta / se
    out = pd.DataFrame({
        "term": names, "coef": beta, "std_err": se, "z": z, "p_value": 2 * stats.norm.sf(np.abs(z)),
        "odds_ratio": np.exp(beta), "or_ci_low": np.exp(beta - 1.96 * se), "or_ci_high": np.exp(beta + 1.96 * se),
    })
    out.attrs.update(fit)
    return out


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    return f"figures/{name}"


def fig_monthly(df):
    m = df.groupby(df.approved_ts.dt.to_period("M")).agg(n=("is_late", "size"), k=("is_late", "sum"))
    m = m[m.n >= 100]
    lo, hi = wilson_ci(m.k, m.n)
    x = m.index.to_timestamp()
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].fill_between(x, 100 * lo, 100 * hi, color=vs.LATE, alpha=0.15, linewidth=0)
    ax[0].plot(x, 100 * m.k / m.n, color=vs.LATE, marker="o", markersize=4)
    ax[0].set_ylabel("Late rate (%)")
    ax[0].set_title("Monthly late-delivery rate (95% Wilson CI)")
    ax[1].bar(x, m.n, width=20, color=vs.ON_TIME)
    ax[1].set_ylabel("Delivered orders")
    return _save(fig, "eda_monthly_late_rate.png")


def fig_delay_distribution(df):
    d = df.delay_days.clip(-40, 30)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bins = np.arange(-40, 31, 1)
    ax.hist(d[d <= 0], bins=bins, color=vs.ON_TIME, label="On time (delivered on/before estimate)")
    ax.hist(d[d > 0], bins=bins, color=vs.LATE, label="Late")
    ax.axvline(0.5, color=vs.TEXT_2, linewidth=1, linestyle="--")
    ax.set_xlabel("Delivery date minus estimated date (days, clipped to [-40, 30])")
    ax.set_ylabel("Orders")
    ax.set_title("Most orders arrive well before the estimate; the late tail is long")
    ax.legend()
    return _save(fig, "eda_delay_distribution.png")


def fig_state(df):
    g = df.groupby("customer_state").agg(n=("is_late", "size"), k=("is_late", "sum"))
    g["rate"] = g.k / g.n
    g["lo"], g["hi"] = wilson_ci(g.k, g.n)
    g = g.sort_values("rate")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(g.index, 100 * g.rate, color=vs.ON_TIME, height=0.7)
    ax.errorbar(100 * g.rate, g.index, xerr=[100 * (g.rate - g.lo), 100 * (g.hi - g.rate)],
                fmt="none", ecolor=vs.TEXT_2, elinewidth=1, capsize=2)
    overall = df.is_late.mean()
    ax.axvline(100 * overall, color=vs.LATE, linewidth=1.5, linestyle="--")
    ax.text(100 * overall, len(g) - 0.4, f" overall {overall:.1%}", color=vs.TEXT_2, va="bottom")
    ax.set_xlabel("Late rate (%) with 95% CI")
    ax.set_title("Late rate by customer state")
    for i, (st, r) in enumerate(g.iterrows()):
        ax.text(100 * r.hi + 0.3, i, f"n={int(r.n):,}", va="center", fontsize=7, color=vs.TEXT_2)
    return _save(fig, "eda_late_rate_by_state.png")


def fig_binned(df, col, label, fname, q=10):
    d = df[[col, "is_late"]].dropna()
    d["bin"] = pd.qcut(d[col], q=q, duplicates="drop")
    g = d.groupby("bin", observed=True).agg(n=("is_late", "size"), k=("is_late", "sum"), x=(col, "median"))
    lo, hi = wilson_ci(g.k, g.n)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.fill_between(g.x, 100 * lo, 100 * hi, color=vs.ON_TIME, alpha=0.15, linewidth=0)
    ax.plot(g.x, 100 * g.k / g.n, color=vs.ON_TIME, marker="o", markersize=5)
    ax.set_xlabel(f"{label} (decile medians)")
    ax.set_ylabel("Late rate (%)")
    ax.set_title(f"Late rate by {label.lower()}")
    return _save(fig, fname)


def fig_review(df):
    g = df.dropna(subset=["avg_review_score"]).groupby("is_late").avg_review_score.apply(
        lambda s: s.round().value_counts(normalize=True)).unstack().fillna(0) * 100
    fig, ax = plt.subplots(figsize=(7, 3.5))
    w = 0.38
    xs = np.arange(1, 6)
    ax.bar(xs - w / 2 - 0.01, g.loc[0].reindex(xs, fill_value=0), width=w, color=vs.ON_TIME, label="On time")
    ax.bar(xs + w / 2 + 0.01, g.loc[1].reindex(xs, fill_value=0), width=w, color=vs.LATE, label="Late")
    ax.set_xticks(xs)
    ax.set_xlabel("Review score (post-outcome — not a predictor)")
    ax.set_ylabel("% of orders")
    ax.set_title("Late orders receive much lower reviews")
    ax.legend()
    return _save(fig, "eda_review_scores.png")


def fig_correlation(df):
    cols = ["approval_delay_hours", "promised_delivery_days", "distance_km", "freight_ratio", "total_weight_g",
            "item_count", "seller_hist_late_rate", "seller_hist_handling_days", "seller_orders_last_7d", "is_late"]
    c = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(c.iloc[i, j]) > 0.6 else vs.TEXT)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    ax.set_title("Spearman correlations (development period)")
    return _save(fig, "eda_correlation.png")


# --------------------------------------------------------------------------------------
def run_eda(df_all: pd.DataFrame) -> dict:
    """df_all: eligible orders with split column. Uses train+valid only."""
    df = df_all[df_all.split.isin(["train", "valid"])].copy()
    res: dict = {}
    n, k = len(df), int(df.is_late.sum())
    lo, hi = wilson_ci(k, n)
    res["overall"] = {"orders": n, "late": k, "late_rate": k / n, "ci95": (float(lo), float(hi)),
                      "period": f"{df.approved_ts.min():%Y-%m-%d} to {df.approved_ts.max():%Y-%m-%d}"}

    desc = df[["actual_delivery_days", "promised_delivery_days", "delay_days", "distance_km", "freight_ratio",
               "total_price", "approval_delay_hours"]].describe(percentiles=[.25, .5, .75, .95]).T
    desc["variance"] = df[desc.index].var()
    res["descriptives"] = desc

    # chi-square: state, region, payment type
    chi = []
    for col in ["customer_region", "customer_state", "payment_type", "product_category"]:
        sub = df[df[col].map(df[col].value_counts()) >= 30]   # sparse cells merged out
        tab = pd.crosstab(sub[col], sub.is_late)
        c2, p, dof, exp = stats.chi2_contingency(tab)
        chi.append({"variable": col, "chi2": c2, "dof": dof, "p_value": p, "cramers_v": cramers_v(tab),
                    "min_expected": exp.min(), "levels": tab.shape[0]})
    res["chi_square"] = pd.DataFrame(chi)

    res["numeric_tests"] = pd.DataFrame([two_group_numeric(df, c) for c in
                                         ["distance_km", "freight_ratio", "approval_delay_hours",
                                          "promised_delivery_days", "total_weight_g", "seller_hist_late_rate"]])

    multi = df.item_count > 1
    res["order_size"] = proportion_diff(df.is_late[multi].sum(), multi.sum(), df.is_late[~multi].sum(), (~multi).sum())
    ne = df.customer_region == "Northeast"
    res["northeast_vs_rest"] = proportion_diff(df.is_late[ne].sum(), ne.sum(), df.is_late[~ne].sum(), (~ne).sum())
    res["logit"] = adjusted_logistic(df)

    res["figures"] = {
        "monthly": fig_monthly(df), "delay": fig_delay_distribution(df), "state": fig_state(df),
        "distance": fig_binned(df, "distance_km", "Distance (km)", "eda_distance_vs_late.png"),
        "freight": fig_binned(df, "freight_ratio", "Freight-to-price ratio", "eda_freight_ratio_vs_late.png"),
        "seller": fig_binned(df, "seller_hist_late_rate", "Seller historical late rate", "eda_seller_history_vs_late.png"),
        "review": fig_review(df), "corr": fig_correlation(df),
    }
    write_report(res)
    return res


def _fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_report(res: dict):
    o = res["overall"]
    nt = res["numeric_tests"].copy()
    nt["diff 95% CI"] = nt.diff_ci95.map(lambda t: f"[{t[0]:.3g}, {t[1]:.3g}]")
    nt["welch_p"] = nt.welch_p.map(_fmt_p)
    nt["mannwhitney_p"] = nt.mannwhitney_p.map(_fmt_p)
    nt = nt[["variable", "mean_late", "mean_on_time", "median_late", "median_on_time", "diff_of_means",
             "diff 95% CI", "welch_p", "cohens_d", "mannwhitney_p", "rank_biserial"]].round(3)
    chi = res["chi_square"].copy()
    chi["p_value"] = chi.p_value.map(_fmt_p)
    lg = res["logit"].copy()
    lg["p_value"] = lg.p_value.map(_fmt_p)
    lg["OR (95% CI)"] = [f"{a:.2f} ({b:.2f}–{c:.2f})" for a, b, c in zip(lg.odds_ratio, lg.or_ci_low, lg.or_ci_high)]
    lg = lg[["term", "coef", "std_err", "p_value", "OR (95% CI)"]].round(3)
    os_, ne = res["order_size"], res["northeast_vs_rest"]
    synthetic = (config.DATA_RAW / "SYNTHETIC_DATA_NOTICE.txt").exists()
    f = res["figures"]
    md = f"""# Statistical findings — delivery lateness

{"> **Synthetic data.** These results come from the schema-faithful synthetic replica. Re-run on the real Olist data before quoting any number." if synthetic else ""}

**Scope.** Development period only (train + validation, {o['period']}); the test period was not examined.
All results are observational associations — they do not establish causes.

## 1. Delivery performance
* Delivered orders analysed: **{o['orders']:,}**; late: **{o['late']:,}** →
  late rate **{o['late_rate']:.2%}** (95% Wilson CI {o['ci95'][0]:.2%}–{o['ci95'][1]:.2%}).
* The late rate is not stable over time: it spikes in the Nov–Dec 2017 peak and again in Feb–Mar 2018.
  A model trained on one period and tested on another must cope with this shift.

![monthly]({f['monthly']})
![delay]({f['delay']})

### Descriptive statistics
{res['descriptives'].round(2).to_markdown()}

## 2. Geography
* Northeast vs. other regions: {ne['p1']:.2%} vs {ne['p2']:.2%} late; difference {100*ne['diff']:.2f} pp
  (95% CI {100*ne['ci95'][0]:.2f} to {100*ne['ci95'][1]:.2f} pp), risk ratio {ne['risk_ratio']:.2f}, p {_fmt_p(ne['p_value'])}.

![state]({f['state']})
![distance]({f['distance']})

## 3. Categorical associations (chi-square; levels with <30 orders dropped)
{chi.round(4).to_markdown(index=False)}

Cramér's V measures effect size: values below 0.1 are weak even when p is tiny — with ~74k orders almost
any difference is "significant", so effect sizes matter more than p-values.

## 4. Late vs on-time numeric comparisons (Welch's t-test + Mann-Whitney U)
{nt.to_markdown(index=False)}

Distributions are skewed, so the Mann-Whitney test and the rank-biserial effect size are the primary read;
Welch's t-test (no equal-variance assumption) is reported for the means.

## 5. Order size
Multi-item orders: {os_['p1']:.2%} late vs single-item {os_['p2']:.2%}; difference {100*os_['diff']:.2f} pp
(95% CI {100*os_['ci95'][0]:.2f} to {100*os_['ci95'][1]:.2f} pp), p {_fmt_p(os_['p_value'])}.

![freight]({f['freight']})
![seller]({f['seller']})

## 6. Adjusted associations — logistic regression (MLE, Wald CIs)
Reference region: Southeast. n = {res['logit'].attrs['n']:,}, McFadden R² = {res['logit'].attrs['mcfadden_r2']:.3f}.

{lg.to_markdown(index=False)}

Odds ratios are per unit shown in the term name (e.g. per 500 km, per +10 pp of seller late rate),
holding the other listed variables fixed. Residual confounding (e.g. by season or carrier) is likely.

## 7. Post-outcome check (reviews — never a predictor)
![review]({f['review']})

## 8. Correlation structure
![corr]({f['corr']})

## Limitations
* Observational data; associations may be confounded (season, carrier, route).
* Distance uses ZIP-prefix centroids — straight-line, not road distance.
* Only orders with an observed delivery outcome are analysed (selection bias toward completed orders).
"""
    (config.REPORTS_DIR / "statistical_findings.md").write_text(encoding="utf-8", data=md)
    summary = {"overall": o, "order_size": os_, "northeast_vs_rest": ne}
    (config.REPORTS_DIR / "eda_summary.json").write_text(encoding="utf-8", data=json.dumps(summary, indent=2, default=float))
