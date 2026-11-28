# Data audit — raw Olist tables


## Table inventory

| table                |    rows |   columns |   duplicate_rows |   cells_missing_pct | primary_key                 | pk_unique   |   pk_duplicates |
|:---------------------|--------:|----------:|-----------------:|--------------------:|:----------------------------|:------------|----------------:|
| orders               |   99441 |         8 |                0 |                0.62 | order_id                    | True        |               0 |
| customers            |   99441 |         5 |                0 |                0    | customer_id                 | True        |               0 |
| order_items          |  112650 |         7 |                0 |                0    | order_id+order_item_id      | True        |               0 |
| products             |   32951 |         9 |                0 |                0.83 | product_id                  | True        |               0 |
| sellers              |    3095 |         4 |                0 |                0    | seller_id                   | True        |               0 |
| payments             |  103886 |         5 |                0 |                0    | order_id+payment_sequential | True        |               0 |
| reviews              |   99224 |         7 |                0 |               21.01 | review_id+order_id          | True        |               0 |
| geolocation          | 1000163 |         5 |           261831 |                0    | -                           |             |             nan |
| category_translation |      71 |         2 |                0 |                0    | product_category_name       | True        |               0 |


## Order status distribution

| order_status   |   orders |
|:---------------|---------:|
| delivered      |    96478 |
| shipped        |     1107 |
| canceled       |      625 |
| unavailable    |      609 |
| invoiced       |      314 |
| processing     |      301 |
| created        |        5 |
| approved       |        2 |


## Missing values (columns with any missing)

| table    | column                        |   missing |   missing_pct |
|:---------|:------------------------------|----------:|--------------:|
| reviews  | review_comment_title          |     87656 |         88.34 |
| reviews  | review_comment_message        |     58247 |         58.7  |
| orders   | order_delivered_customer_date |      2965 |          2.98 |
| products | product_name_lenght           |       610 |          1.85 |
| products | product_category_name         |       610 |          1.85 |
| products | product_description_lenght    |       610 |          1.85 |
| products | product_photos_qty            |       610 |          1.85 |
| orders   | order_delivered_carrier_date  |      1783 |          1.79 |
| orders   | order_approved_at             |       160 |          0.16 |
| products | product_length_cm             |         2 |          0.01 |
| products | product_weight_g              |         2 |          0.01 |
| products | product_width_cm              |         2 |          0.01 |
| products | product_height_cm             |         2 |          0.01 |


## Foreign-key coverage

| relationship                                                                  |   child_values |   unmatched |   coverage_pct |
|:------------------------------------------------------------------------------|---------------:|------------:|---------------:|
| orders.customer_id -> customers.customer_id                                   |          99441 |           0 |        100     |
| order_items.order_id -> orders.order_id                                       |         112650 |           0 |        100     |
| order_items.product_id -> products.product_id                                 |         112650 |           0 |        100     |
| order_items.seller_id -> sellers.seller_id                                    |         112650 |           0 |        100     |
| payments.order_id -> orders.order_id                                          |         103886 |           0 |        100     |
| reviews.order_id -> orders.order_id                                           |          99224 |           0 |        100     |
| customers.customer_zip_code_prefix -> geolocation.geolocation_zip_code_prefix |          99441 |         278 |         99.72  |
| sellers.seller_zip_code_prefix -> geolocation.geolocation_zip_code_prefix     |           3095 |           7 |         99.774 |
| products.product_category_name -> category_translation.product_category_name  |          32341 |          13 |         99.96  |


## Timestamp validity

| check                                          |   violations |
|:-----------------------------------------------|-------------:|
| approved before purchase                       |            0 |
| carrier pickup before approval                 |         1359 |
| delivered before carrier pickup                |           23 |
| delivered before purchase                      |            0 |
| estimate before purchase                       |            0 |
| delivered status but no delivery date          |            8 |
| delivered status but no approval date          |           14 |
| delivery date present but status not delivered |            6 |


## Numeric sanity checks

| table       | check                         |   count | note            |
|:------------|:------------------------------|--------:|:----------------|
| order_items | price <= 0                    |       0 |                 |
| order_items | freight < 0                   |       0 |                 |
| order_items | freight == 0 (free shipping?) |     383 | inspected, kept |
| payments    | payment <= 0                  |       9 | inspected, kept |
| payments    | installments < 1              |       2 | inspected, kept |
| products    | weight <= 0                   |       4 | inspected, kept |


Implausible values are inspected and documented, not silently deleted. Geolocation duplicates are harmless because ZIP-prefix centroids are averaged.
