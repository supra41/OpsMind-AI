# Data

## Source
**Olist Brazilian E-Commerce Public Dataset** — Kaggle: <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>
(licence: CC BY-NC-SA 4.0 — non-commercial use, attribute Olist). Anonymised marketplace orders, 2016–2018.
It is **not Amazon data**.

## Getting the real data
1. Download the zip from Kaggle (free account) and extract the 9 CSV files into `data/raw/`:
   `olist_customers_dataset.csv, olist_geolocation_dataset.csv, olist_order_items_dataset.csv,
   olist_order_payments_dataset.csv, olist_order_reviews_dataset.csv, olist_orders_dataset.csv,
   olist_products_dataset.csv, olist_sellers_dataset.csv, product_category_name_translation.csv`
2. Delete `data/raw/SYNTHETIC_DATA_NOTICE.txt` if present.
3. `python run_pipeline.py`

## Synthetic replica (used to build and test this repo)
`python scripts/generate_synthetic_olist.py` (or `python run_pipeline.py --synthetic`) writes the same 9 files
with identical names, columns, formats, keys and known quirks (missing categories, duplicate geolocation rows,
multi-seller orders, voucher splits, delivered orders without a delivery date, …). Volumes and patterns
(≈99.4k orders, ≈9% late, Black Friday 2017, early-2018 delay spike, North-East / RJ delays) mirror the real
dataset, but **every row is generated** — results on it are not real findings.

## Folders
* `raw/` — original CSVs (git-ignored)
* `processed/` — `olist.db` (raw tables in SQLite), `order_level_dataset.csv` (one row per order),
  `opsmind_app.db` (predictions + explanations for the dashboard). All git-ignored and re-created by the pipeline.
