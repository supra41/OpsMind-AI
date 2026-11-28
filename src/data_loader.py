"""Load the raw Olist CSVs, put them into SQLite, and audit data quality."""
from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pandas as pd

from src import config


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle (straight-line) distance in km. Returns None if any input is missing."""
    if None in (lat1, lng1, lat2, lng2):
        return None
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dlmb = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def connect(db_path: Path = config.RAW_DB) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.create_function("haversine", 4, haversine_km, deterministic=True)
    return con


def load_raw_tables(raw_dir: Path = config.DATA_RAW) -> dict[str, pd.DataFrame]:
    missing = [f for f in config.RAW_FILES if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw files in {raw_dir}: {missing}\n"
            "Download the Olist dataset from Kaggle, or run: python scripts/generate_synthetic_olist.py")
    return {table: pd.read_csv(raw_dir / f, low_memory=False) for f, table in config.RAW_FILES.items()}


def build_raw_database(raw_dir: Path = config.DATA_RAW, db_path: Path = config.RAW_DB) -> dict[str, pd.DataFrame]:
    """Write each raw CSV to its own SQLite table (replacing existing tables)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tables = load_raw_tables(raw_dir)
    with connect(db_path) as con:
        for name, df in tables.items():
            df.to_sql(name, con, if_exists="replace", index=False, chunksize=20_000)
        con.execute("CREATE INDEX IF NOT EXISTS ix_items_order ON order_items(order_id)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_pay_order ON payments(order_id)")
        con.execute("CREATE INDEX IF NOT EXISTS ix_geo_zip ON geolocation(geolocation_zip_code_prefix)")
    return tables


# --------------------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------------------
def profile_tables(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in tables.items():
        pk = config.PRIMARY_KEYS.get(name)
        rows.append({
            "table": name,
            "rows": len(df),
            "columns": df.shape[1],
            "duplicate_rows": int(df.duplicated().sum()),
            "cells_missing_pct": round(100 * df.isna().mean().mean(), 2),
            "primary_key": "+".join(pk) if pk else "-",
            "pk_unique": bool(not df.duplicated(pk).any()) if pk else None,
            "pk_duplicates": int(df.duplicated(pk).sum()) if pk else None,
        })
    return pd.DataFrame(rows)


def missing_values(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in tables.items():
        for col, n in df.isna().sum().items():
            if n:
                rows.append({"table": name, "column": col, "missing": int(n), "missing_pct": round(100 * n / len(df), 2)})
    return pd.DataFrame(rows).sort_values("missing_pct", ascending=False) if rows else pd.DataFrame(
        columns=["table", "column", "missing", "missing_pct"])


def foreign_key_coverage(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for child, ccol, parent, pcol in config.FOREIGN_KEYS:
        values = tables[child][ccol].dropna()
        covered = values.isin(set(tables[parent][pcol].dropna()))
        rows.append({"relationship": f"{child}.{ccol} -> {parent}.{pcol}",
                     "child_values": len(values), "unmatched": int((~covered).sum()),
                     "coverage_pct": round(100 * covered.mean(), 3)})
    return pd.DataFrame(rows)


def timestamp_checks(orders: pd.DataFrame) -> pd.DataFrame:
    o = orders.copy()
    cols = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
            "order_delivered_customer_date", "order_estimated_delivery_date"]
    for c in cols:
        o[c] = pd.to_datetime(o[c], errors="coerce")
    checks = {
        "approved before purchase": (o.order_approved_at < o.order_purchase_timestamp).sum(),
        "carrier pickup before approval": (o.order_delivered_carrier_date < o.order_approved_at).sum(),
        "delivered before carrier pickup": (o.order_delivered_customer_date < o.order_delivered_carrier_date).sum(),
        "delivered before purchase": (o.order_delivered_customer_date < o.order_purchase_timestamp).sum(),
        "estimate before purchase": (o.order_estimated_delivery_date < o.order_purchase_timestamp.dt.normalize()).sum(),
        "delivered status but no delivery date": ((o.order_status == "delivered") & o.order_delivered_customer_date.isna()).sum(),
        "delivered status but no approval date": ((o.order_status == "delivered") & o.order_approved_at.isna()).sum(),
        "delivery date present but status not delivered": ((o.order_status != "delivered") & o.order_delivered_customer_date.notna()).sum(),
    }
    return pd.DataFrame({"check": list(checks), "violations": [int(v) for v in checks.values()]})


def numeric_sanity(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    checks = [
        ("order_items", "price", lambda s: s <= 0),
        ("order_items", "freight_value", lambda s: s < 0),
        ("order_items", "freight_value", lambda s: s == 0),
        ("payments", "payment_value", lambda s: s <= 0),
        ("payments", "payment_installments", lambda s: s < 1),
        ("products", "product_weight_g", lambda s: s <= 0),
    ]
    names = ["price <= 0", "freight < 0", "freight == 0 (free shipping?)", "payment <= 0",
             "installments < 1", "weight <= 0"]
    rows = []
    for (t, c, f), n in zip(checks, names):
        s = tables[t][c]
        rows.append({"table": t, "check": n, "count": int(f(s).sum()), "note": "inspected, kept" if f(s).sum() else ""})
    return pd.DataFrame(rows)


def run_audit(tables: dict[str, pd.DataFrame], out_md: Path = config.REPORTS_DIR / "data_audit.md") -> dict:
    prof = profile_tables(tables)
    miss = missing_values(tables)
    fk = foreign_key_coverage(tables)
    ts = timestamp_checks(tables["orders"])
    num = numeric_sanity(tables)
    status = tables["orders"].order_status.value_counts().rename_axis("order_status").reset_index(name="orders")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    notice = (config.DATA_RAW / "SYNTHETIC_DATA_NOTICE.txt")
    banner = ("> **Data source: SYNTHETIC replica of the Olist schema** (see data/README.md). "
              "Re-run on the real Kaggle files for real findings.\n\n") if notice.exists() else ""
    md = [
        "# Data audit — raw Olist tables\n", banner,
        "## Table inventory\n", prof.to_markdown(index=False), "\n",
        "## Order status distribution\n", status.to_markdown(index=False), "\n",
        "## Missing values (columns with any missing)\n", miss.to_markdown(index=False), "\n",
        "## Foreign-key coverage\n", fk.to_markdown(index=False), "\n",
        "## Timestamp validity\n", ts.to_markdown(index=False), "\n",
        "## Numeric sanity checks\n", num.to_markdown(index=False), "\n",
        "Implausible values are inspected and documented, not silently deleted. "
        "Geolocation duplicates are harmless because ZIP-prefix centroids are averaged.\n",
    ]
    out_md.write_text(encoding="utf-8", data="\n".join(md))
    return {"profile": prof, "missing": miss, "fk": fk, "timestamps": ts, "numeric": num, "status": status}
