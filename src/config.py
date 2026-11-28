"""Central configuration: paths, target definition, feature lists, split and model settings."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SQL_DIR = ROOT / "sql"

RAW_DB = DATA_PROCESSED / "olist.db"            # raw CSVs loaded into SQLite
APP_DB = DATA_PROCESSED / "opsmind_app.db"      # predictions + explanations for the dashboard
ORDER_DATASET = DATA_PROCESSED / "order_level_dataset.csv"

SEED = 42

# CSV file -> SQLite table name
RAW_FILES = {
    "olist_orders_dataset.csv": "orders",
    "olist_customers_dataset.csv": "customers",
    "olist_order_items_dataset.csv": "order_items",
    "olist_products_dataset.csv": "products",
    "olist_sellers_dataset.csv": "sellers",
    "olist_order_payments_dataset.csv": "payments",
    "olist_order_reviews_dataset.csv": "reviews",
    "olist_geolocation_dataset.csv": "geolocation",
    "product_category_name_translation.csv": "category_translation",
}

# Primary keys we expect to be unique in each raw table
PRIMARY_KEYS = {
    "orders": ["order_id"],
    "customers": ["customer_id"],
    "order_items": ["order_id", "order_item_id"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "payments": ["order_id", "payment_sequential"],
    "reviews": ["review_id", "order_id"],
    "category_translation": ["product_category_name"],
}

# Foreign-key relationships: (child table, child col, parent table, parent col)
FOREIGN_KEYS = [
    ("orders", "customer_id", "customers", "customer_id"),
    ("order_items", "order_id", "orders", "order_id"),
    ("order_items", "product_id", "products", "product_id"),
    ("order_items", "seller_id", "sellers", "seller_id"),
    ("payments", "order_id", "orders", "order_id"),
    ("reviews", "order_id", "orders", "order_id"),
    ("customers", "customer_zip_code_prefix", "geolocation", "geolocation_zip_code_prefix"),
    ("sellers", "seller_zip_code_prefix", "geolocation", "geolocation_zip_code_prefix"),
    ("products", "product_category_name", "category_translation", "product_category_name"),
]

# --------------------------------------------------------------------------------------
# Target and prediction moment
# --------------------------------------------------------------------------------------
PREDICTION_MOMENT = "order_approved_at"
# Olist's estimated delivery date has day granularity (00:00:00). Comparing the delivery
# timestamp with midnight would label every same-day delivery as late, so an order is late
# when it is delivered on a calendar day AFTER the estimated date.
TARGET = "is_late"
TIME_COL = "approved_ts"

# Columns that only exist after the outcome (or after t0). Kept for EDA, never used as features.
POST_OUTCOME_COLUMNS = [
    "delivered_ts", "carrier_ts", "actual_delivery_days", "delay_days", "avg_review_score",
    "order_status", "is_late",
]

NUMERIC_FEATURES = [
    "approval_delay_hours",
    "promised_delivery_days",
    "days_remaining_at_approval",
    "item_count",
    "distinct_products",
    "seller_count",
    "category_count",
    "total_price",
    "total_freight",
    "freight_ratio",
    "avg_item_price",
    "total_weight_g",
    "max_product_weight_g",
    "total_volume_cm3",
    "distance_km",
    "same_state",
    "payment_count",
    "max_installments",
    "seller_shipping_window_days",
    "seller_prior_orders",
    "seller_orders_last_7d",
    "seller_hist_late_rate",
    "seller_hist_n_outcomes",
    "seller_hist_handling_days",
    "purchase_dow",
    "purchase_hour",
    "purchase_month",
]
CATEGORICAL_FEATURES = [
    "customer_state",
    "customer_region",
    "seller_state",
    "product_category",
    "payment_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Human-readable feature names (used by SHAP plots, dashboard and the assistant)
FEATURE_LABELS = {
    "approval_delay_hours": "Payment approval delay (hours)",
    "promised_delivery_days": "Promised delivery window (days)",
    "days_remaining_at_approval": "Days left in promise at approval",
    "item_count": "Number of items",
    "distinct_products": "Distinct products",
    "seller_count": "Number of sellers",
    "category_count": "Number of categories",
    "total_price": "Order value (R$)",
    "total_freight": "Freight charged (R$)",
    "freight_ratio": "Freight-to-price ratio",
    "avg_item_price": "Average item price (R$)",
    "total_weight_g": "Total weight (g)",
    "max_product_weight_g": "Heaviest item (g)",
    "total_volume_cm3": "Total volume (cm³)",
    "distance_km": "Seller-customer distance (km, straight line)",
    "same_state": "Seller and customer in same state",
    "payment_count": "Payment records",
    "max_installments": "Installments",
    "seller_shipping_window_days": "Seller dispatch deadline (days)",
    "seller_prior_orders": "Seller's prior orders",
    "seller_orders_last_7d": "Seller's orders in last 7 days",
    "seller_hist_late_rate": "Seller's historical late rate",
    "seller_hist_n_outcomes": "Seller's observed past deliveries",
    "seller_hist_handling_days": "Seller's historical dispatch time (days)",
    "purchase_dow": "Purchase weekday",
    "purchase_hour": "Purchase hour",
    "purchase_month": "Purchase month",
    "customer_state": "Customer state",
    "customer_region": "Customer region",
    "seller_state": "Seller state",
    "product_category": "Product category",
    "payment_type": "Payment type",
}

# --------------------------------------------------------------------------------------
# Chronological split (on the prediction timestamp). Chosen after inspecting the time
# distribution in notebook 01/03: ~70% train, ~15% validation, ~15% test.
# --------------------------------------------------------------------------------------
TRAIN_END = "2018-03-01"      # train:      approved_ts <  TRAIN_END
VALID_END = "2018-05-15"      # validation: TRAIN_END <= approved_ts < VALID_END
                              # test:       approved_ts >= VALID_END

# Operational setting: the team can review this share of orders
REVIEW_CAPACITY = 0.10
MEDIUM_RISK_SHARE = 0.30      # top 30% (but not top 10%) = Medium risk

# Seller-history smoothing (minimum-history handling)
SELLER_PRIOR_STRENGTH = 10    # pseudo-observations pulled towards the global rate

MODEL_VERSION = "opsmind-v1.0"
