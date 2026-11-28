#!/usr/bin/env python3
"""
Generate a synthetic replica of the Olist Brazilian E-Commerce Public Dataset.

WHY THIS EXISTS
---------------
The real dataset lives on Kaggle (requires a login). This script produces the
same 9 CSV files, with the same file names, column names (including Olist's
original typos such as `product_name_lenght`), data types, formats, key
relationships and data-quality quirks, so the whole OpsMind pipeline can be
built and tested end to end. When you download the real data, drop the CSVs into
data/raw/ and re-run the pipeline - no code changes needed.

IMPORTANT: every metric produced on this data is a SYNTHETIC-DATA result.
Do not put those numbers on a resume; re-measure on the real Olist data.

What is mirrored from the real dataset
--------------------------------------
* ~99.4k orders, Sept 2016 - Oct 2018, with the real monthly volume curve and
  the Black Friday 2017 spike.
* Order status mix (delivered / shipped / canceled / unavailable / ...).
* Brazilian states, CEP (ZIP) prefix ranges per state, city names, lat/lng.
* 1-to-many structure: multi-item orders, ~1.3% multi-seller orders,
  multiple payment rows (vouchers + card), duplicate reviews.
* Estimated delivery date is date-only (00:00:00), as in Olist.
* Late rate around 8% among delivered orders, higher in the North-East and RJ,
  peaks in late 2017 / early 2018 and during the May 2018 truckers' strike.
* Quirks: products without category, categories missing from the translation
  table, delivered orders with null delivery date, missing geolocation for a
  few ZIP prefixes.

Usage:  python scripts/generate_synthetic_olist.py --out data/raw --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Reference tables
# --------------------------------------------------------------------------------------
# state: customer share %, seller share %, capital lat, lng, CEP prefix lo, hi,
#        extra last-mile delay (days, NOT reflected in the platform estimate), region
STATES = {
    "SP": (42.0, 59.7, -23.55, -46.63, 1000, 19999, 0.0, "SE"),
    "RJ": (12.9, 5.4, -22.91, -43.17, 20000, 28999, 2.2, "SE"),
    "MG": (11.7, 7.9, -19.92, -43.94, 30000, 39999, 0.2, "SE"),
    "RS": (5.5, 4.2, -30.03, -51.23, 90000, 99999, 0.7, "S"),
    "PR": (5.1, 11.3, -25.43, -49.27, 80000, 87999, 0.0, "S"),
    "SC": (3.7, 6.1, -27.60, -48.55, 88000, 89999, 1.3, "S"),
    "BA": (3.4, 0.6, -12.97, -38.50, 40000, 48999, 2.4, "NE"),
    "DF": (2.2, 1.0, -15.79, -47.88, 70000, 72799, 0.6, "CO"),
    "ES": (2.0, 0.8, -20.32, -40.34, 29000, 29999, 1.9, "SE"),
    "GO": (2.0, 1.3, -16.69, -49.25, 72800, 76799, 0.9, "CO"),
    "PE": (1.7, 0.3, -8.05, -34.88, 50000, 56999, 1.5, "NE"),
    "CE": (1.3, 0.4, -3.73, -38.52, 60000, 63999, 2.8, "NE"),
    "PA": (1.0, 0.1, -1.46, -48.50, 66000, 68899, 1.9, "N"),
    "MT": (0.9, 0.2, -15.60, -56.10, 78000, 78899, 0.6, "CO"),
    "MA": (0.75, 0.05, -2.53, -44.30, 65000, 65999, 3.8, "NE"),
    "MS": (0.7, 0.1, -20.47, -54.62, 79000, 79999, 1.7, "CO"),
    "PB": (0.54, 0.2, -7.12, -34.86, 58000, 58999, 1.6, "NE"),
    "PI": (0.5, 0.05, -5.09, -42.80, 64000, 64999, 3.0, "NE"),
    "RN": (0.49, 0.2, -5.79, -35.21, 59000, 59999, 1.5, "NE"),
    "AL": (0.42, 0.05, -9.67, -35.74, 57000, 57999, 4.3, "NE"),
    "SE": (0.35, 0.05, -10.91, -37.07, 49000, 49999, 3.3, "NE"),
    "TO": (0.28, 0.05, -10.18, -48.33, 77000, 77999, 2.1, "N"),
    "RO": (0.25, 0.1, -8.76, -63.90, 76800, 76999, -1.0, "N"),
    "AM": (0.15, 0.05, -3.12, -60.02, 69000, 69299, -0.5, "N"),
    "AC": (0.08, 0.03, -9.97, -67.81, 69900, 69999, 0.0, "N"),
    "AP": (0.07, 0.02, 0.03, -51.07, 68900, 68999, 0.0, "N"),
    "RR": (0.05, 0.02, 2.82, -60.67, 69300, 69399, 1.9, "N"),
}
REGION_TRANSIT = {"SE": 1.0, "S": 1.05, "CO": 1.15, "NE": 1.35, "N": 1.55}

CITIES = {
    "SP": ["sao paulo", "campinas", "guarulhos", "santo andre", "sorocaba", "ribeirao preto",
           "santos", "osasco", "sao jose dos campos", "sao bernardo do campo", "jundiai", "piracicaba"],
    "RJ": ["rio de janeiro", "niteroi", "nova iguacu", "duque de caxias", "sao goncalo", "petropolis"],
    "MG": ["belo horizonte", "uberlandia", "contagem", "juiz de fora", "betim", "montes claros"],
    "RS": ["porto alegre", "caxias do sul", "canoas", "pelotas", "santa maria"],
    "PR": ["curitiba", "londrina", "maringa", "ponta grossa", "cascavel"],
    "SC": ["florianopolis", "joinville", "blumenau", "itajai", "sao jose"],
    "BA": ["salvador", "feira de santana", "vitoria da conquista", "camacari"],
    "DF": ["brasilia", "taguatinga", "ceilandia"],
    "ES": ["vitoria", "vila velha", "serra", "cariacica"],
    "GO": ["goiania", "anapolis", "aparecida de goiania", "rio verde"],
    "PE": ["recife", "jaboatao dos guararapes", "olinda", "caruaru"],
    "CE": ["fortaleza", "caucaia", "juazeiro do norte", "sobral"],
    "PA": ["belem", "ananindeua", "santarem", "maraba"],
    "MT": ["cuiaba", "varzea grande", "rondonopolis"],
    "MA": ["sao luis", "imperatriz", "timon"],
    "MS": ["campo grande", "dourados", "tres lagoas"],
    "PB": ["joao pessoa", "campina grande"],
    "PI": ["teresina", "parnaiba"],
    "RN": ["natal", "mossoro", "parnamirim"],
    "AL": ["maceio", "arapiraca"],
    "SE": ["aracaju", "nossa senhora do socorro"],
    "TO": ["palmas", "araguaina"],
    "RO": ["porto velho", "ji-parana"],
    "AM": ["manaus", "parintins"],
    "AC": ["rio branco"],
    "AP": ["macapa"],
    "RR": ["boa vista"],
}

# (portuguese, english, share weight, median weight g, median price R$)
CATEGORIES = [
    ("cama_mesa_banho", "bed_bath_table", 9.9, 1300, 70), ("beleza_saude", "health_beauty", 8.6, 600, 90),
    ("esporte_lazer", "sports_leisure", 7.7, 900, 80), ("moveis_decoracao", "furniture_decor", 7.4, 2600, 85),
    ("informatica_acessorios", "computers_accessories", 6.9, 500, 90), ("utilidades_domesticas", "housewares", 6.2, 1400, 70),
    ("relogios_presentes", "watches_gifts", 5.3, 350, 160), ("telefonia", "telephony", 4.0, 250, 40),
    ("ferramentas_jardim", "garden_tools", 3.9, 1800, 85), ("automotivo", "auto", 3.8, 1000, 95),
    ("brinquedos", "toys", 3.7, 900, 85), ("cool_stuff", "cool_stuff", 3.4, 1500, 140),
    ("perfumaria", "perfumery", 3.1, 450, 100), ("bebes", "baby", 2.7, 1700, 110),
    ("eletronicos", "electronics", 2.4, 400, 60), ("papelaria", "stationery", 2.2, 700, 70),
    ("fashion_bolsas_e_acessorios", "fashion_bags_accessories", 1.8, 400, 60), ("pet_shop", "pet_shop", 1.7, 1300, 85),
    ("moveis_escritorio", "office_furniture", 1.5, 9000, 160), ("consoles_games", "consoles_games", 1.0, 500, 110),
    ("malas_acessorios", "luggage_accessories", 1.0, 3500, 130), ("construcao_ferramentas_construcao", "construction_tools_construction", 0.8, 2500, 120),
    ("eletrodomesticos", "home_appliances", 0.7, 3000, 120), ("instrumentos_musicais", "musical_instruments", 0.6, 1800, 200),
    ("eletroportateis", "small_appliances", 0.6, 4000, 230), ("casa_construcao", "home_construction", 0.5, 2000, 110),
    ("livros_interesse_geral", "books_general_interest", 0.5, 500, 70), ("alimentos", "food", 0.45, 700, 50),
    ("moveis_sala", "furniture_living_room", 0.45, 6000, 150), ("casa_conforto", "home_confort", 0.4, 3000, 120),
    ("bebidas", "drinks", 0.3, 1200, 50), ("audio", "audio", 0.33, 600, 120),
    ("market_place", "market_place", 0.28, 1500, 90), ("construcao_ferramentas_iluminacao", "construction_tools_lights", 0.27, 1200, 110),
    ("climatizacao", "air_conditioning", 0.26, 3000, 170), ("moveis_cozinha_area_de_servico_jantar_e_jardim", "kitchen_dining_laundry_garden_furniture", 0.25, 5000, 150),
    ("industria_comercio_e_negocios", "industry_commerce_and_business", 0.24, 3000, 140), ("alimentos_bebidas", "food_drink", 0.24, 900, 55),
    ("fashion_calcados", "fashion_shoes", 0.23, 900, 110), ("linha_industrial_cozinha", "kitchen_dining", 0.22, 2500, 120),
    ("construcao_ferramentas_jardim", "costruction_tools_garden", 0.21, 2000, 100), ("eletrodomesticos_2", "home_appliances_2", 0.21, 8000, 400),
    ("agro_industria_e_comercio", "agro_industry_and_commerce", 0.19, 4000, 250), ("artes", "art", 0.18, 900, 110),
    ("pcs", "computers", 0.17, 7000, 1100), ("sinalizacao_e_seguranca", "signaling_and_security", 0.17, 2000, 110),
    ("construcao_ferramentas_seguranca", "construction_tools_safety", 0.16, 1500, 200), ("artigos_de_natal", "christmas_supplies", 0.13, 900, 60),
    ("fashion_roupa_masculina", "fashion_male_clothing", 0.11, 400, 80), ("fashion_underwear_e_moda_praia", "fashion_underwear_beach", 0.11, 250, 70),
    ("telefonia_fixa", "fixed_telephony", 0.23, 400, 200), ("moveis_quarto", "furniture_bedroom", 0.09, 6000, 180),
    ("livros_tecnicos", "books_technical", 0.23, 700, 70), ("artigos_de_festas", "party_supplies", 0.04, 700, 90),
    ("livros_importados", "books_imported", 0.05, 600, 80), ("musica", "music", 0.03, 400, 90),
    ("moveis_colchao_e_estofado", "furniture_mattress_and_upholstery", 0.03, 8000, 120), ("casa_conforto_2", "home_comfort_2", 0.03, 1500, 30),
    ("dvds_blu_ray", "dvds_blu_ray", 0.05, 300, 80), ("cine_foto", "cine_photo", 0.06, 500, 90),
    ("fashion_roupa_feminina", "fashion_female_clothing", 0.04, 350, 70), ("fashion_esporte", "fashion_sport", 0.03, 400, 70),
    ("tablets_impressao_imagem", "tablets_printing_image", 0.07, 500, 90), ("flores", "flowers", 0.03, 600, 35),
    ("artes_e_artesanato", "arts_and_craftmanship", 0.02, 500, 75), ("fraldas_higiene", "diapers_and_hygiene", 0.03, 2000, 40),
    ("la_cuisine", "la_cuisine", 0.01, 1500, 150), ("fashion_roupa_infanto_juvenil", "fashion_childrens_clothes", 0.01, 300, 70),
    ("seguros_e_servicos", "security_and_services", 0.002, 800, 280), ("cds_dvds_musicais", "cds_dvds_musicals", 0.01, 300, 50),
    ("portateis_casa_forno_e_cafe", "small_appliances_home_oven_and_coffee", 0.07, 3500, 600),
    # Present in products but missing from the translation table (real Olist quirk)
    ("pc_gamer", None, 0.01, 6000, 200), ("portateis_cozinha_e_preparadores_de_alimentos", None, 0.01, 3000, 200),
]

# Approximate real Olist monthly order counts (purchase month)
MONTHLY = {
    "2016-09": 4, "2016-10": 324, "2016-12": 1, "2017-01": 800, "2017-02": 1780, "2017-03": 2682,
    "2017-04": 2404, "2017-05": 3700, "2017-06": 3245, "2017-07": 4026, "2017-08": 4331,
    "2017-09": 4285, "2017-10": 4631, "2017-11": 7544, "2017-12": 5673, "2018-01": 7269,
    "2018-02": 6728, "2018-03": 7211, "2018-04": 6939, "2018-05": 6873, "2018-06": 6167,
    "2018-07": 6292, "2018-08": 6512, "2018-09": 16, "2018-10": 4,
}
SNAPSHOT = pd.Timestamp("2018-10-17 17:30:00")
DAY = np.timedelta64(86400, "s")


def hex_ids(rng: np.random.Generator, n: int) -> np.ndarray:
    """32-char lowercase hex ids, like Olist's anonymised keys (unique)."""
    out: set[str] = set()
    ids = []
    while len(ids) < n:
        a = rng.integers(0, 2**63, size=n, dtype=np.int64)
        b = rng.integers(0, 2**63, size=n, dtype=np.int64)
        for x, y in zip(a, b):
            s = f"{x:016x}{y:016x}"
            if s not in out:
                out.add(s)
                ids.append(s)
                if len(ids) == n:
                    break
    return np.array(ids)


def fmt_ts(values) -> pd.Series:
    s = pd.Series(pd.to_datetime(values)).dt.floor("s")
    return s.dt.strftime("%Y-%m-%d %H:%M:%S").where(s.notna(), None)


def haversine(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------------------
def build_geography(rng):
    """ZIP prefixes per state, each mapped to a city with a centroid."""
    rows = []
    for st, (cshare, _, lat, lng, lo, hi, _, _) in STATES.items():
        n_prefix = int(max(25, cshare * 330))
        prefixes = np.sort(rng.choice(np.arange(lo, hi + 1), size=min(n_prefix, hi - lo + 1), replace=False))
        cities = CITIES[st]
        # capital owns the lowest ~45% of the CEP range (as in Brazil)
        city_offsets = [(0.0, 0.0)] + [tuple(rng.uniform(-2.5, 2.5, 2)) for _ in cities[1:]]
        cut = int(len(prefixes) * 0.45)
        for i, p in enumerate(prefixes):
            ci = 0 if i < cut or len(cities) == 1 else 1 + (i % (len(cities) - 1))
            dlat, dlng = city_offsets[ci]
            rows.append((int(p), cities[ci], st, lat + dlat + rng.normal(0, 0.08), lng + dlng + rng.normal(0, 0.08)))
    return pd.DataFrame(rows, columns=["zip", "city", "state", "lat", "lng"])


def pick_zip(rng, geo, states, capital_bias=0.0):
    out = np.empty(len(states), dtype=np.int64)
    for st in np.unique(states):
        idx = np.where(states == st)[0]
        cand = geo.index[geo.state == st].to_numpy()
        w = np.ones(len(cand))
        w[: max(1, int(len(cand) * 0.45))] *= 1.0 + capital_bias
        out[idx] = rng.choice(cand, size=len(idx), p=w / w.sum())
    return out


def congestion(ts: pd.Series) -> np.ndarray:
    """Network congestion multiplier on handling/transit (not known in advance)."""
    d = ts.dt.normalize()
    f = np.ones(len(ts))
    f[(d >= "2017-11-20") & (d <= "2017-12-22")] = 1.4   # Black Friday / Christmas
    f[(d >= "2018-02-10") & (d <= "2018-03-31")] = 1.45   # early-2018 backlog
    f[(d >= "2018-05-18") & (d <= "2018-06-05")] = 1.45   # truckers' strike (May 2018)
    return f


def estimate_padding(ts: pd.Series) -> np.ndarray:
    """Platform's estimate padding (days). Tighter estimates in early 2018."""
    d = ts.dt.normalize()
    pad = np.full(len(ts), 10.5)
    pad[d < "2017-06-01"] = 11.0
    pad[(d >= "2018-01-15") & (d <= "2018-04-15")] = 8.5
    pad[d > "2018-04-15"] = 10.0
    return pad


def main(out: Path, seed: int):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- geography ----------------
    geo = build_geography(rng)
    state_codes = np.array(list(STATES))
    cshare = np.array([STATES[s][0] for s in state_codes]); cshare /= cshare.sum()
    sshare = np.array([STATES[s][1] for s in state_codes]); sshare /= sshare.sum()

    # ---------------- sellers ----------------
    n_sellers = 3095
    seller_id = hex_ids(rng, n_sellers)
    s_state = rng.choice(state_codes, size=n_sellers, p=sshare)
    s_geo = pick_zip(rng, geo, s_state, capital_bias=1.5)
    s_handling = rng.lognormal(np.log(3.0), 0.45, n_sellers)          # days to hand to carrier
    s_bad = rng.random(n_sellers) < 0.08                              # unreliable sellers
    s_handling[s_bad] *= rng.uniform(2.0, 3.5, s_bad.sum())
    s_jitter = np.where(s_bad, 0.9, 0.45)
    s_pop = np.minimum(rng.pareto(1.5, n_sellers) + 0.05, 80.0)                         # popularity (heavy tail)
    sellers = pd.DataFrame({
        "seller_id": seller_id,
        "seller_zip_code_prefix": geo.loc[s_geo, "zip"].to_numpy(),
        "seller_city": geo.loc[s_geo, "city"].to_numpy(),
        "seller_state": s_state,
    })

    # ---------------- products ----------------
    n_products = 32951
    cat_names = [c[0] for c in CATEGORIES]
    cat_w = np.array([c[2] for c in CATEGORIES]); cat_w /= cat_w.sum()
    # each seller specialises in 1-3 categories
    seller_cats = [rng.choice(len(CATEGORIES), size=rng.integers(1, 4), replace=False, p=cat_w) for _ in range(n_sellers)]
    p_seller = rng.choice(n_sellers, size=n_products, p=s_pop / s_pop.sum())
    p_cat = np.array([rng.choice(seller_cats[s]) for s in p_seller])
    med_w = np.array([CATEGORIES[c][3] for c in p_cat]); med_p = np.array([CATEGORIES[c][4] for c in p_cat])
    weight = np.clip(np.round(rng.lognormal(np.log(med_w), 0.9)), 50, 40425)
    vol = weight * rng.lognormal(np.log(4.5), 0.5, n_products)         # cm^3 (≈ density)
    side = np.cbrt(vol)
    length = np.clip(np.round(side * rng.uniform(0.9, 1.8, n_products)), 7, 105)
    height = np.clip(np.round(side * rng.uniform(0.4, 1.1, n_products)), 2, 105)
    width = np.clip(np.round(side * rng.uniform(0.7, 1.4, n_products)), 6, 118)
    base_price = np.clip(np.round(rng.lognormal(np.log(med_p), 0.75), 2), 0.85, 6735)
    products = pd.DataFrame({
        "product_id": hex_ids(rng, n_products),
        "product_category_name": np.array(cat_names, dtype=object)[p_cat],
        "product_name_lenght": rng.integers(5, 77, n_products).astype(float),
        "product_description_lenght": np.clip(rng.lognormal(np.log(600), 0.7, n_products).round(), 4, 3992),
        "product_photos_qty": np.clip(rng.geometric(0.45, n_products), 1, 20).astype(float),
        "product_weight_g": weight, "product_length_cm": length,
        "product_height_cm": height, "product_width_cm": width,
    })
    # quirks: 610 products without category / text metadata, 2 without dimensions
    no_cat = rng.choice(n_products, 610, replace=False)
    products.loc[no_cat, ["product_category_name", "product_name_lenght", "product_description_lenght", "product_photos_qty"]] = np.nan
    no_dim = rng.choice(np.setdiff1d(np.arange(n_products), no_cat), 2, replace=False)
    products.loc[no_dim, ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]] = np.nan
    prod_pop = rng.pareto(1.3, n_products) + 0.02
    products_by_seller = pd.Series(np.arange(n_products)).groupby(p_seller).apply(np.array).to_dict()

    # ---------------- orders: purchase timestamps ----------------
    ts_list = []
    for month, n in MONTHLY.items():
        start = pd.Timestamp(month + "-01")
        days = pd.date_range(start, start + pd.offsets.MonthEnd(0), freq="D")
        if month == "2018-10":
            days = days[days <= "2018-10-17"]
        if month == "2016-09":
            days = days[days >= "2016-09-04"]
        w = np.where(days.dayofweek < 5, 1.0, 0.8)
        w[days.dayofweek == 0] = 1.15
        if month == "2017-11":
            w[days.day == 24] *= 9; w[days.day.isin([23, 25])] *= 2.2
        d = rng.choice(days, size=n, p=w / w.sum())
        hw = np.array([2, 1, .5, .3, .2, .3, .8, 1.6, 3, 4.2, 5.3, 5.5, 5.4,
                       5.6, 5.5, 5.2, 5.4, 5, 4.8, 5, 5.3, 5.3, 4.8, 3.7])
        hours = rng.choice(24, size=n, p=hw / hw.sum())
        ts_list.append(pd.to_datetime(d) + pd.to_timedelta(hours, "h") + pd.to_timedelta(rng.integers(0, 3600, n), "s"))
    purchase = pd.Series(np.sort(np.concatenate([t.to_numpy() for t in ts_list])))
    n_orders = len(purchase)
    order_id = hex_ids(rng, n_orders)

    # ---------------- customers (one customer_id per order) ----------------
    c_state = rng.choice(state_codes, size=n_orders, p=cshare)
    c_geo = pick_zip(rng, geo, c_state, capital_bias=0.8)
    unique_pool = hex_ids(rng, 96096)
    c_unique = unique_pool[np.r_[np.arange(96096), rng.integers(0, 96096, n_orders - 96096)]]
    rng.shuffle(c_unique)
    customers = pd.DataFrame({
        "customer_id": hex_ids(rng, n_orders),
        "customer_unique_id": c_unique,
        "customer_zip_code_prefix": geo.loc[c_geo, "zip"].to_numpy(),
        "customer_city": geo.loc[c_geo, "city"].to_numpy(),
        "customer_state": c_state,
    })

    # ---------------- order items ----------------
    n_items = rng.choice([1, 2, 3, 4, 5, 6], size=n_orders, p=[0.9, 0.076, 0.013, 0.006, 0.003, 0.002])
    seller_p = s_pop / s_pop.sum()
    item_rows = []
    first_seller = rng.choice(n_sellers, size=n_orders, p=seller_p)
    for o in range(n_orders):
        s = first_seller[o]
        prods = products_by_seller.get(s)
        if prods is None:
            prods = products_by_seller[rng.choice(list(products_by_seller))]
        pw = prod_pop[prods]; pw = pw / pw.sum()
        p0 = rng.choice(prods, p=pw)
        lst = [(s, p0)]
        for k in range(1, n_items[o]):
            u = rng.random()
            if u < 0.55:
                lst.append((s, p0))                              # same product repeated
            elif u < 0.88:
                lst.append((s, rng.choice(prods, p=pw)))          # another product, same seller
            else:                                                 # a second seller
                s2 = rng.choice(n_sellers, p=seller_p)
                pr2 = products_by_seller.get(s2, prods)
                lst.append((s2 if s2 in products_by_seller else s, rng.choice(pr2)))
        for k, (ss, pp) in enumerate(lst, start=1):
            item_rows.append((o, k, ss, pp))
    items = pd.DataFrame(item_rows, columns=["o", "order_item_id", "s", "p"])

    # distances seller -> customer (for freight and delivery simulation)
    s_lat, s_lng = geo.loc[s_geo[items.s], "lat"].to_numpy(), geo.loc[s_geo[items.s], "lng"].to_numpy()
    c_lat, c_lng = geo.loc[c_geo[items.o], "lat"].to_numpy(), geo.loc[c_geo[items.o], "lng"].to_numpy()
    items["dist"] = haversine(s_lat, s_lng, c_lat, c_lng)
    w_kg = np.nan_to_num(products.product_weight_g.to_numpy()[items.p], nan=1000) / 1000
    items["price"] = np.round(base_price[items.p] * rng.lognormal(0, 0.05, len(items)), 2)
    items["freight_value"] = np.round(np.clip(
        (5.5 + 2.3 * w_kg ** 0.65 + 0.0055 * items.dist) * rng.lognormal(0, 0.22, len(items)), 0, 410), 2)
    zero_f = rng.random(len(items)) < 0.003
    items.loc[zero_f, "freight_value"] = 0.0

    # ---------------- payments & approval ----------------
    order_value = items.assign(v=items.price + items.freight_value).groupby("o").v.sum().to_numpy()
    pay_type = rng.choice(["credit_card", "boleto", "voucher", "debit_card"], size=n_orders, p=[0.755, 0.195, 0.035, 0.015])
    appr_hours = np.where(pay_type == "boleto", rng.lognormal(np.log(30), 0.6, n_orders),
                          rng.lognormal(np.log(0.3), 1.2, n_orders))
    appr_hours = np.where(rng.random(n_orders) < 0.04, appr_hours + rng.uniform(12, 72, n_orders), appr_hours)
    weekend = purchase.dt.dayofweek.to_numpy() >= 5
    appr_hours = np.where(weekend & (pay_type == "boleto"), appr_hours + 24, appr_hours)
    approved = purchase + pd.to_timedelta(appr_hours, "h")

    # ---------------- status ----------------
    u = rng.random(n_orders)
    status = np.full(n_orders, "delivered", dtype=object)
    status[u < 0.0063] = "canceled"
    status[(u >= 0.0063) & (u < 0.0124)] = "unavailable"
    status[(u >= 0.0124) & (u < 0.0156)] = "invoiced"
    status[(u >= 0.0156) & (u < 0.0186)] = "processing"
    lost = (u >= 0.0186) & (u < 0.0296)                                   # in transit / lost -> shipped
    status[lost] = "shipped"
    # September/October 2018 orders are mostly cancelled in the real data
    late_tail = purchase.to_numpy() >= np.datetime64("2018-09-01")
    status[late_tail] = rng.choice(["canceled", "created", "approved", "canceled"], size=late_tail.sum())

    # ---------------- estimated delivery (known at purchase) ----------------
    o_dist_max = items.groupby("o").dist.max().to_numpy()
    region = np.array([STATES[s][7] for s in c_state])
    rfac = np.array([REGION_TRANSIT[r] for r in region])
    pad = estimate_padding(purchase)
    promised = np.clip(np.round(4 + 0.0046 * o_dist_max * rfac + 2.6 * rfac + pad + rng.normal(0, 2.5, n_orders)), 3, 60)
    estimated = purchase.dt.normalize() + pd.to_timedelta(promised, "D")

    # ---------------- actual handling & delivery ----------------
    order_sellers = items.groupby("o").s.agg(list)
    hand = np.empty(n_orders)
    for o, ss in enumerate(order_sellers):
        ss = np.array(ss)
        hand[o] = np.max(s_handling[ss] * rng.lognormal(0, s_jitter[ss]))
    multi_seller = items.groupby("o").s.nunique().to_numpy() > 1
    heavy = items.assign(w=w_kg).groupby("o").w.sum().to_numpy()
    cong = congestion(approved)
    hand = hand * cong + 0.6 * multi_seller + 0.04 * np.clip(heavy, 0, 40)
    carrier = approved + pd.to_timedelta(hand, "D")
    lastmile = np.array([STATES[s][6] for s in c_state])
    transit = (2.2 + 0.0038 * o_dist_max * rfac) * cong * rng.lognormal(0, 0.33, n_orders) \
        + np.clip(rng.normal(lastmile, 1.2 + 0.25 * np.abs(lastmile)), -1, None)
    shock = rng.random(n_orders) < 0.022                                  # unpredictable disruptions
    transit = transit + shock * rng.uniform(5, 25, n_orders)
    transit = np.clip(transit, 0.6, None)
    delivered = carrier + pd.to_timedelta(transit, "D")
    delivered = delivered.dt.normalize() + pd.to_timedelta(rng.uniform(8, 21, n_orders), "h")

    # orders delivered after the snapshot are still "shipped"
    in_transit = (status == "delivered") & (delivered > SNAPSHOT).to_numpy()
    status[in_transit] = "shipped"

    approved_out = approved.copy()
    carrier_out = carrier.copy()
    delivered_out = delivered.copy()
    for st_, keep_appr, keep_car, keep_del in [
        ("canceled", 0.92, 0.12, 0.01), ("unavailable", 1.0, 0.0, 0.0), ("invoiced", 1.0, 0.0, 0.0),
        ("processing", 1.0, 0.0, 0.0), ("shipped", 1.0, 1.0, 0.0), ("created", 0.0, 0.0, 0.0), ("approved", 1.0, 0.0, 0.0)]:
        m = status == st_
        approved_out[m & (rng.random(n_orders) > keep_appr)] = pd.NaT
        carrier_out[m & (rng.random(n_orders) > keep_car)] = pd.NaT
        delivered_out[m & (rng.random(n_orders) > keep_del)] = pd.NaT
    # carrier date never after snapshot
    carrier_out[(carrier_out > SNAPSHOT).to_numpy()] = pd.NaT
    # quirks: delivered orders with null approval (14) / carrier (2) / delivery date (8)
    dl = np.where(status == "delivered")[0]
    approved_out[rng.choice(dl, 14, replace=False)] = pd.NaT
    carrier_out[rng.choice(dl, 2, replace=False)] = pd.NaT
    delivered_out[rng.choice(dl, 8, replace=False)] = pd.NaT

    orders = pd.DataFrame({
        "order_id": order_id,
        "customer_id": customers.customer_id.to_numpy(),
        "order_status": status,
        "order_purchase_timestamp": fmt_ts(purchase),
        "order_approved_at": fmt_ts(approved_out),
        "order_delivered_carrier_date": fmt_ts(carrier_out),
        "order_delivered_customer_date": fmt_ts(delivered_out),
        "order_estimated_delivery_date": fmt_ts(estimated),
    })

    # ---------------- items table output ----------------
    ship_limit = approved.to_numpy()[items.o] + (rng.uniform(5.5, 7.5, len(items)) * 86400).astype("timedelta64[s]")
    order_items = pd.DataFrame({
        "order_id": order_id[items.o],
        "order_item_id": items.order_item_id,
        "product_id": products.product_id.to_numpy()[items.p],
        "seller_id": seller_id[items.s],
        "shipping_limit_date": fmt_ts(ship_limit),
        "price": items.price,
        "freight_value": items.freight_value,
    })
    # cancelled/unavailable orders without items (real: ~775 orders have no items)
    no_items = np.isin(status, ["unavailable", "created"]) & (rng.random(n_orders) < 0.9)
    order_items = order_items[~np.isin(order_items.order_id, order_id[no_items])]

    # ---------------- payments output ----------------
    pay_rows = []
    for o in range(n_orders):
        v = round(float(order_value[o]), 2)
        t = pay_type[o]
        if t == "credit_card":
            inst = int(np.clip(rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12], p=[.5, .12, .1, .08, .06, .05, .04, .04, .01])
                               + (v > 300) * rng.integers(0, 4), 1, 24))
            if rng.random() < 0.025:                      # voucher + card split
                vv = round(v * rng.uniform(0.1, 0.6), 2)
                pay_rows += [(order_id[o], 1, "voucher", 1, vv), (order_id[o], 2, "credit_card", inst, round(v - vv, 2))]
            else:
                pay_rows.append((order_id[o], 1, t, inst, v))
        elif t == "voucher":
            k = rng.choice([1, 2, 3, 4], p=[.6, .25, .1, .05])
            parts = rng.dirichlet(np.ones(k)) * v
            for j, pv in enumerate(parts, start=1):
                pay_rows.append((order_id[o], j, "voucher", 1, round(float(pv), 2)))
        else:
            pay_rows.append((order_id[o], 1, t, 1, v))
    for o in rng.choice(np.where(status == "canceled")[0], 3, replace=False):
        pay_rows.append((order_id[o], 1, "not_defined", 1, 0.0))
    payments = pd.DataFrame(pay_rows, columns=["order_id", "payment_sequential", "payment_type",
                                               "payment_installments", "payment_value"])
    payments.loc[payments.sample(2, random_state=seed).index, "payment_installments"] = 0

    # ---------------- reviews (post-outcome) ----------------
    late_flag = (delivered.dt.normalize() > estimated).to_numpy() & (status == "delivered")
    has_review = rng.random(n_orders) < 0.992
    ro = np.where(has_review)[0]
    ro = np.r_[ro, rng.choice(ro, 551)]                                  # duplicate reviews per order
    base = np.where(status[ro] == "delivered", np.where(late_flag[ro], 2.4, 4.3), 1.8)
    score = np.clip(np.round(rng.normal(base, 1.1)), 1, 5).astype(int)
    created = np.where(pd.isna(delivered_out.to_numpy()[ro]), estimated.to_numpy()[ro], delivered_out.to_numpy()[ro])
    created = pd.Series(pd.to_datetime(created)).dt.normalize() + pd.to_timedelta(rng.integers(0, 4, len(ro)), "D")
    answered = created + pd.to_timedelta(rng.lognormal(np.log(30), 0.8, len(ro)), "h")
    good = ["recomendo", "otimo produto", "chegou antes do prazo", "muito bom", "produto de qualidade"]
    bad = ["ainda nao recebi", "atrasou muito", "produto veio errado", "nao recomendo", "pessimo atendimento"]
    msg = np.where(score >= 4, rng.choice(good, len(ro)), rng.choice(bad, len(ro))).astype(object)
    msg[rng.random(len(ro)) < 0.58] = None
    title = np.where(score >= 4, rng.choice(["Recomendo", "Super recomendo", "Otimo"], len(ro)),
                     rng.choice(["Nao recomendo", "Atraso", "Ruim"], len(ro))).astype(object)
    title[rng.random(len(ro)) < 0.88] = None
    reviews = pd.DataFrame({
        "review_id": hex_ids(rng, len(ro)), "order_id": order_id[ro], "review_score": score,
        "review_comment_title": title, "review_comment_message": msg,
        "review_creation_date": fmt_ts(created), "review_answer_timestamp": fmt_ts(answered),
    })

    # ---------------- geolocation (several rows per prefix, a few prefixes missing) ----------------
    reps = rng.integers(1, 9, len(geo))
    g = geo.loc[geo.index.repeat(reps)].reset_index(drop=True)
    missing_prefix = rng.choice(geo.zip.unique(), 60, replace=False)
    g = g[~g.zip.isin(missing_prefix)]
    geolocation = pd.DataFrame({
        "geolocation_zip_code_prefix": g.zip.to_numpy(),
        "geolocation_lat": (g.lat + rng.normal(0, 0.02, len(g))).round(6).to_numpy(),
        "geolocation_lng": (g.lng + rng.normal(0, 0.02, len(g))).round(6).to_numpy(),
        "geolocation_city": g.city.to_numpy(),
        "geolocation_state": g.state.to_numpy(),
    })
    geolocation = pd.concat([geolocation, geolocation.sample(800, random_state=seed)])  # exact duplicate rows

    translation = pd.DataFrame([(c[0], c[1]) for c in CATEGORIES if c[1] is not None],
                               columns=["product_category_name", "product_category_name_english"])

    # ---------------- write ----------------
    files = {
        "olist_customers_dataset.csv": customers,
        "olist_geolocation_dataset.csv": geolocation,
        "olist_order_items_dataset.csv": order_items,
        "olist_order_payments_dataset.csv": payments,
        "olist_order_reviews_dataset.csv": reviews,
        "olist_orders_dataset.csv": orders,
        "olist_products_dataset.csv": products,
        "olist_sellers_dataset.csv": sellers,
        "product_category_name_translation.csv": translation,
    }
    for name, df in files.items():
        df.to_csv(out / name, index=False)
        print(f"{name:42s} {len(df):>9,d} rows")
    dl_mask = (status == "delivered") & ~pd.isna(delivered_out.to_numpy())
    print(f"\nLate rate among delivered orders: {late_flag[dl_mask].mean():.2%}")
    (out / "SYNTHETIC_DATA_NOTICE.txt").write_text(encoding="utf-8", data=
        "These CSVs were generated by scripts/generate_synthetic_olist.py (seed=%d).\n"
        "They mirror the schema of the Olist Brazilian E-Commerce Public Dataset but are NOT real data.\n"
        "Replace them with the real Kaggle files to obtain real results.\n" % seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "raw")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.out, a.seed)
