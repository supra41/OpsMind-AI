-- =====================================================================================
-- OpsMind AI — order-level analytical dataset (SQLite)
--
-- One row per order. Every one-to-many table (items, payments, reviews) is aggregated
-- to order level BEFORE it is joined to orders, so no join can multiply rows.
--
-- Prediction moment t0 = order_approved_at. Columns computed from information after t0
-- are prefixed in the comments with [POST-OUTCOME] and are excluded from model features.
--
-- Requires the Python UDF haversine(lat1, lng1, lat2, lng2) registered on the connection.
-- =====================================================================================
WITH
-- 1) ZIP-prefix centroids (geolocation has many rows per prefix, incl. exact duplicates)
geo_centroid AS (
    SELECT geolocation_zip_code_prefix AS zip_prefix,
           AVG(geolocation_lat)        AS lat,
           AVG(geolocation_lng)        AS lng
    FROM geolocation
    GROUP BY geolocation_zip_code_prefix
),

-- 2) Orders with parsed timestamps. Estimated delivery date is day-granular.
orders_clean AS (
    SELECT o.order_id,
           o.customer_id,
           o.order_status,
           datetime(o.order_purchase_timestamp)      AS purchase_ts,
           datetime(o.order_approved_at)             AS approved_ts,
           datetime(o.order_delivered_carrier_date)  AS carrier_ts,      -- [POST-OUTCOME]
           datetime(o.order_delivered_customer_date) AS delivered_ts,    -- [POST-OUTCOME]
           date(o.order_estimated_delivery_date)     AS estimated_date
    FROM orders o
),

-- 3) Item-level enrichment: product, category, seller and straight-line distance
items_enriched AS (
    SELECT oi.order_id,
           oi.order_item_id,
           oi.product_id,
           oi.seller_id,
           oi.price,
           oi.freight_value,
           datetime(oi.shipping_limit_date)                                   AS shipping_limit_ts,
           COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category,
           p.product_weight_g,
           p.product_length_cm * p.product_height_cm * p.product_width_cm     AS volume_cm3,
           s.seller_state,
           c.customer_state,
           haversine(sg.lat, sg.lng, cg.lat, cg.lng)                          AS item_distance_km
    FROM order_items oi
    JOIN orders_clean o            ON o.order_id = oi.order_id
    JOIN customers c               ON c.customer_id = o.customer_id
    LEFT JOIN products p           ON p.product_id = oi.product_id
    LEFT JOIN category_translation t ON t.product_category_name = p.product_category_name
    LEFT JOIN sellers s            ON s.seller_id = oi.seller_id
    LEFT JOIN geo_centroid sg      ON sg.zip_prefix = s.seller_zip_code_prefix
    LEFT JOIN geo_centroid cg      ON cg.zip_prefix = c.customer_zip_code_prefix
),

-- 4) Items aggregated to one row per order
items_agg AS (
    SELECT order_id,
           COUNT(*)                          AS item_count,
           COUNT(DISTINCT product_id)        AS distinct_products,
           COUNT(DISTINCT seller_id)         AS seller_count,
           COUNT(DISTINCT category)          AS category_count,
           SUM(price)                        AS total_price,
           SUM(freight_value)                AS total_freight,
           AVG(price)                        AS avg_item_price,
           SUM(product_weight_g)             AS total_weight_g,
           MAX(product_weight_g)             AS max_product_weight_g,
           SUM(volume_cm3)                   AS total_volume_cm3,
           MAX(item_distance_km)             AS distance_km,          -- longest leg (multi-seller safe)
           MIN(CASE WHEN seller_state = customer_state THEN 1 ELSE 0 END) AS same_state,
           MIN(shipping_limit_ts)            AS first_shipping_limit_ts
    FROM items_enriched
    GROUP BY order_id
),

-- 5) Dominant category per order (highest item value), using a window function
category_ranked AS (
    SELECT order_id, category,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY SUM(price) DESC, category) AS rn
    FROM items_enriched
    GROUP BY order_id, category
),

-- 6) Primary seller per order (largest share of item value) — keeps multi-seller info
--    in seller_count instead of picking an arbitrary seller
seller_ranked AS (
    SELECT order_id, seller_id, seller_state,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY SUM(price) DESC, seller_id) AS rn
    FROM items_enriched
    GROUP BY order_id, seller_id, seller_state
),

-- 7) Seller workload history known at t0: prior orders and orders in the previous 7 days.
--    These count the seller's order book (not outcomes), so they are available at approval.
order_seller AS (
    SELECT DISTINCT ie.order_id, ie.seller_id,
           julianday(COALESCE(o.approved_ts, o.purchase_ts)) AS t0_jd
    FROM items_enriched ie
    JOIN orders_clean o ON o.order_id = ie.order_id
),
seller_workload AS (
    SELECT order_id, seller_id,
           COUNT(*) OVER (PARTITION BY seller_id ORDER BY t0_jd
                          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)        AS prior_orders,
           COUNT(*) OVER (PARTITION BY seller_id ORDER BY t0_jd
                          RANGE BETWEEN 7.0 PRECEDING AND CURRENT ROW) - 1         AS orders_last_7d
    FROM order_seller
),
seller_workload_agg AS (
    SELECT order_id,
           MIN(prior_orders)   AS seller_prior_orders,      -- least experienced seller in order
           MAX(orders_last_7d) AS seller_orders_last_7d     -- busiest seller in order
    FROM seller_workload
    GROUP BY order_id
),

-- 8) Payments aggregated to one row per order
payments_ranked AS (
    SELECT order_id, payment_type,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY SUM(payment_value) DESC, payment_type) AS rn
    FROM payments
    GROUP BY order_id, payment_type
),
payments_agg AS (
    SELECT order_id,
           COUNT(*)                                                   AS payment_count,
           SUM(payment_value)                                         AS payment_total,
           MAX(payment_installments)                                  AS max_installments,
           MAX(CASE WHEN payment_type = 'voucher' THEN 1 ELSE 0 END)  AS uses_voucher
    FROM payments
    GROUP BY order_id
),

-- 9) [POST-OUTCOME] reviews — EDA only, never a predictor
reviews_agg AS (
    SELECT order_id, AVG(review_score) AS avg_review_score, COUNT(*) AS review_count
    FROM reviews
    GROUP BY order_id
)

-- 10) Final order-level table
SELECT
    o.order_id,
    o.order_status,
    o.purchase_ts,
    o.approved_ts,
    o.carrier_ts,
    o.delivered_ts,
    o.estimated_date,
    c.customer_state,
    CASE
        WHEN c.customer_state IN ('SP','RJ','MG','ES')                          THEN 'Southeast'
        WHEN c.customer_state IN ('PR','SC','RS')                               THEN 'South'
        WHEN c.customer_state IN ('DF','GO','MT','MS')                          THEN 'Center-West'
        WHEN c.customer_state IN ('BA','SE','AL','PE','PB','RN','CE','PI','MA') THEN 'Northeast'
        ELSE 'North'
    END                                                                         AS customer_region,
    sr.seller_state,
    cr.category                                                                 AS product_category,
    pr.payment_type,

    -- time features (known at t0)
    (julianday(o.approved_ts) - julianday(o.purchase_ts)) * 24.0                AS approval_delay_hours,
    julianday(o.estimated_date) - julianday(date(o.purchase_ts))                AS promised_delivery_days,
    julianday(o.estimated_date) - julianday(o.approved_ts)                      AS days_remaining_at_approval,
    julianday(ia.first_shipping_limit_ts) - julianday(o.approved_ts)            AS seller_shipping_window_days,
    CAST(strftime('%w', o.purchase_ts) AS INTEGER)                              AS purchase_dow,
    CAST(strftime('%H', o.purchase_ts) AS INTEGER)                              AS purchase_hour,
    CAST(strftime('%m', o.purchase_ts) AS INTEGER)                              AS purchase_month,

    -- order composition
    ia.item_count, ia.distinct_products, ia.seller_count, ia.category_count,
    ia.total_price, ia.total_freight, ia.avg_item_price,
    CASE WHEN ia.total_price > 0 THEN ia.total_freight / ia.total_price END     AS freight_ratio,
    CASE
        WHEN ia.total_price < 50   THEN 'low (<R$50)'
        WHEN ia.total_price < 200  THEN 'mid (R$50-200)'
        ELSE 'high (>=R$200)'
    END                                                                         AS order_value_band,
    ia.total_weight_g, ia.max_product_weight_g, ia.total_volume_cm3,
    ia.distance_km, ia.same_state,

    -- payments
    COALESCE(pa.payment_count, 0)                                               AS payment_count,
    pa.payment_total,
    pa.max_installments,
    COALESCE(pa.uses_voucher, 0)                                                AS uses_voucher,

    -- seller workload at t0
    sw.seller_prior_orders,
    sw.seller_orders_last_7d,

    -- [POST-OUTCOME] fields for EDA and target construction
    julianday(o.delivered_ts) - julianday(o.purchase_ts)                        AS actual_delivery_days,
    julianday(date(o.delivered_ts)) - julianday(o.estimated_date)               AS delay_days,
    rv.avg_review_score,

    -- target: only orders with an observed delivery outcome get a label
    CASE
        WHEN o.order_status = 'delivered' AND o.delivered_ts IS NOT NULL AND o.estimated_date IS NOT NULL
        THEN CASE WHEN date(o.delivered_ts) > o.estimated_date THEN 1 ELSE 0 END
    END                                                                         AS is_late,
    CASE
        WHEN o.order_status = 'delivered' AND o.delivered_ts IS NOT NULL
             AND o.approved_ts IS NOT NULL AND ia.order_id IS NOT NULL THEN 1 ELSE 0
    END                                                                         AS eligible

FROM orders_clean o
JOIN customers c               ON c.customer_id = o.customer_id
LEFT JOIN items_agg ia         ON ia.order_id = o.order_id
LEFT JOIN category_ranked cr   ON cr.order_id = o.order_id AND cr.rn = 1
LEFT JOIN seller_ranked sr     ON sr.order_id = o.order_id AND sr.rn = 1
LEFT JOIN payments_ranked pr   ON pr.order_id = o.order_id AND pr.rn = 1
LEFT JOIN payments_agg pa      ON pa.order_id = o.order_id
LEFT JOIN seller_workload_agg sw ON sw.order_id = o.order_id
LEFT JOIN reviews_agg rv       ON rv.order_id = o.order_id
ORDER BY o.purchase_ts;
