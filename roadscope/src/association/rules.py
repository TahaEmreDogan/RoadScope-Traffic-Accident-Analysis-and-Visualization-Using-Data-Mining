import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

from src.preprocessing.data import LABELS


def transactions(df):
    fields = ["weather_conditions", "road_surface_conditions", "light_conditions",
              "road_type", "urban_or_rural_area", "collision_severity"]
    titles = ["Hava", "Yol", "Işık", "Yol tipi", "Bölge", "Şiddet"]
    baskets = []
    for _, row in df.iterrows():
        items = [f"{title}={row[col + '_label']}" for col, title in zip(fields, titles)]
        speed = row.speed_limit
        band = "Bilinmiyor" if pd.isna(speed) else ("≤30 mph" if speed <= 30 else "31–50 mph" if speed <= 50 else ">50 mph")
        hour = int(row.hour)
        period = "Bilinmiyor" if hour < 0 else ("Gece" if hour < 6 else "Sabah" if hour < 12 else "Öğleden sonra" if hour < 18 else "Akşam")
        baskets.append(items + [f"Hız={band}", f"Zaman={period}"])
    return baskets


def mine_rules(df, support=.03, confidence=.5, lift=1.0, limit=20000):
    sample = df.sample(min(limit, len(df)), random_state=42)
    encoder = TransactionEncoder()
    encoded = encoder.fit_transform(transactions(sample))
    basket = pd.DataFrame(encoded, columns=encoder.columns_)
    frequent = apriori(basket, min_support=support, use_colnames=True, max_len=3)
    if frequent.empty or not frequent.itemsets.map(len).ge(2).any():
        return pd.DataFrame(), len(sample)
    rules = association_rules(frequent, num_itemsets=len(basket), metric="confidence", min_threshold=confidence)
    rules = rules.loc[rules.lift >= lift].copy()
    if rules.empty:
        return rules, len(sample)
    for col in ["antecedents", "consequents"]:
        rules[col] = rules[col].map(lambda s: " + ".join(sorted(s)))
    return rules.sort_values(["lift", "confidence"], ascending=False), len(sample)
