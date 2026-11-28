# Join validation & leakage audit

## Join validation (one row per order, no inflation)

| check                                    |         observed |         expected | passed   |
|:-----------------------------------------|-----------------:|-----------------:|:---------|
| rows == raw orders                       |  99441           |  99441           | True     |
| order_id unique                          |      0           |      0           | True     |
| sum(total_price) == sum(items.price)     |      1.35916e+07 |      1.35916e+07 | True     |
| sum(total_freight) == sum(items.freight) |      2.25191e+06 |      2.25191e+06 | True     |
| sum(item_count) == item rows             | 112650           | 112650           | True     |
| sum(payment_count) == payment rows       | 103886           | 103886           | True     |
| eligible orders have a target            |      0           |      0           | True     |
| non-delivered orders never labelled      |      0           |      0           | True     |

## Eligibility / exclusions

| reason                                              |   orders |
|:----------------------------------------------------|---------:|
| eligible                                            |    96456 |
| status not delivered (no observed outcome)          |     2963 |
| no approval timestamp (prediction moment undefined) |       14 |
| delivered but no delivery date                      |        8 |

Final supervised dataset: **96,456 orders**, late rate **6.77%**.


## Chronological split (by approval time)

| split   |   orders | late_rate   | first               | last                |
|:--------|---------:|:------------|:--------------------|:--------------------|
| train   |    57149 | 6.55%       | 2016-09-15 12:16:38 | 2018-02-28 23:48:19 |
| valid   |    17587 | 10.68%      | 2018-03-01 00:08:30 | 2018-05-14 23:30:45 |
| test    |    21720 | 4.2%        | 2018-05-15 00:11:03 | 2018-08-29 15:10:26 |

## Leakage audit

| check                                                                         | detail                                      | passed   |
|:------------------------------------------------------------------------------|:--------------------------------------------|:---------|
| No post-outcome column is a feature                                           | none                                        | True     |
| review_score excluded from features                                           | excluded                                    | True     |
| Every feature has a documented availability                                   |                                             | True     |
| Seller history uses only outcomes before t0 (brute-force check on 300 orders) | 0 mismatches                                | True     |
| Own outcome never inside its own history                                      | by construction: delivered_ts > approved_ts | True     |

## Feature availability at prediction moment (t0 = order_approved_at)

| feature                     | how it is known at t0                                                    |
|:----------------------------|:-------------------------------------------------------------------------|
| approval_delay_hours        | approved_at - purchase_timestamp; both known at t0                       |
| promised_delivery_days      | estimated date shown to the customer at purchase                         |
| days_remaining_at_approval  | estimated date - approved_at; known at t0                                |
| item_count                  | order basket, known at purchase                                          |
| distinct_products           | order basket, known at purchase                                          |
| seller_count                | order basket, known at purchase                                          |
| category_count              | order basket, known at purchase                                          |
| total_price                 | order basket, known at purchase                                          |
| total_freight               | freight quoted at checkout                                               |
| freight_ratio               | freight / price, known at purchase                                       |
| avg_item_price              | order basket, known at purchase                                          |
| total_weight_g              | product catalogue attribute                                              |
| max_product_weight_g        | product catalogue attribute                                              |
| total_volume_cm3            | product catalogue attribute                                              |
| distance_km                 | seller & customer ZIP centroids (static)                                 |
| same_state                  | seller & customer location (static)                                      |
| payment_count               | payment records created at checkout                                      |
| max_installments            | chosen at checkout                                                       |
| seller_shipping_window_days | seller dispatch deadline set when the order is approved                  |
| seller_prior_orders         | count of the seller's earlier orders (order book, no outcomes)           |
| seller_orders_last_7d       | seller's orders approved in the 7 days up to t0                          |
| seller_hist_late_rate       | late rate of the seller's orders DELIVERED strictly before t0 (smoothed) |
| seller_hist_n_outcomes      | number of the seller's deliveries observed strictly before t0            |
| seller_hist_handling_days   | seller's mean dispatch time for pickups observed strictly before t0      |
| purchase_dow                | calendar                                                                 |
| purchase_hour               | calendar                                                                 |
| purchase_month              | calendar                                                                 |
| customer_state              | customer profile                                                         |
| customer_region             | derived from customer_state                                              |
| seller_state                | primary seller profile                                                   |
| product_category            | product catalogue                                                        |
| payment_type                | chosen at checkout                                                       |

## Target definition

`is_late = 1` if the order was delivered on a calendar day after `order_estimated_delivery_date`. The estimate is day-granular (00:00:00), so a timestamp comparison would mark every same-day delivery as late. Cancelled, unavailable and in-transit orders get **no label** (they are not on-time).
