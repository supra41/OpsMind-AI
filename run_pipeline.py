#!/usr/bin/env python3
"""Run the full OpsMind AI pipeline end to end.

    python run_pipeline.py                 # all stages
    python run_pipeline.py --stages data eda
    python run_pipeline.py --synthetic     # generate the synthetic Olist replica first

Stages: data -> eda -> train -> dl -> explain (writes reports/, models/, data/processed/)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import warnings

from src import config

STAGES = ["data", "eda", "train", "dl", "explain"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    ap.add_argument("--synthetic", action="store_true", help="generate synthetic Olist CSVs into data/raw first")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    for d in (config.DATA_PROCESSED, config.MODELS_DIR, config.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        subprocess.run([sys.executable, str(config.ROOT / "scripts" / "generate_synthetic_olist.py")], check=True)

    from src import data_loader, dl_model, feature_engineering, reporting, scoring, stats_analysis, train
    t_all = time.perf_counter()
    dl = None

    if "data" in args.stages:
        print("[1/5] Loading raw CSVs into SQLite, auditing, building order-level dataset ...")
        tables = data_loader.build_raw_database()
        data_loader.run_audit(tables)
        df = feature_engineering.build_dataset(tables)
        el = df[df.eligible == 1]
        print(f"      {len(df):,} orders -> {len(el):,} eligible, late rate {el.is_late.mean():.2%}")

    df = feature_engineering.load_order_dataset()

    if "eda" in args.stages:
        print("[2/5] EDA and statistical tests (train + validation period) ...")
        stats_analysis.run_eda(df)

    if "train" in args.stages:
        print("[3/5] Training classical models with chronological validation ...")
        out = train.train_all(df)
        card = train.save_artifacts(out)
        print(f"      selected: {card['model_name']}  test PR-AUC={card['test_metrics']['pr_auc']:.4f}  "
              f"ROC-AUC={card['test_metrics']['roc_auc']:.4f}")

    if "dl" in args.stages:
        print("[4/5] Neural-network benchmark ...")
        dl = dl_model.run_dl_experiment(df)
        dl_model.append_to_reports(dl)
        print(f"      {dl['name']}: test PR-AUC={dl['test_metrics']['pr_auc']:.4f}")

    if "explain" in args.stages:
        print("[5/5] SHAP explanations, scoring store and model report ...")
        pipeline, card = train.load_model()
        info = scoring.build_store(df, pipeline, card)
        if dl is None and (config.REPORTS_DIR / "dl_experiment.json").exists():
            import json
            dl = json.loads((config.REPORTS_DIR / "dl_experiment.json").read_text(encoding="utf-8"))
        reporting.write_model_report(card, dl, info)
        print(f"      scored {info['n_scored']:,} orders, explained {info['n_explained']:,} ({info['backend']})")

    print(f"Done in {time.perf_counter() - t_all:.0f}s. Reports in {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
