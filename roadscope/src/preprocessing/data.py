from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data/raw/collisions_2024.csv"
SOURCE_URL = "https://www.gov.uk/government/statistical-data-sets/road-safety-open-data"
CSV_URL = "https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2024.csv"

# DfT STATS19 collision codes. Unknown values remain explicit categories.
LABELS = {
    "collision_severity": {1: "Ölümlü", 2: "Ağır", 3: "Hafif"},
    "weather_conditions": {1: "Açık", 2: "Yağmur", 3: "Kar", 4: "Açık, kuvvetli rüzgâr", 5: "Yağmur, kuvvetli rüzgâr", 6: "Kar, kuvvetli rüzgâr", 7: "Sis", 8: "Diğer", 9: "Bilinmiyor", -1: "Bilinmiyor"},
    "road_surface_conditions": {1: "Kuru", 2: "Islak", 3: "Kar", 4: "Buz", 5: "Su birikintisi", 6: "Yağ veya dizel", 7: "Çamur", 9: "Bilinmiyor", -1: "Bilinmiyor"},
    "light_conditions": {1: "Gün ışığı", 4: "Karanlık, aydınlatılmış", 5: "Karanlık, ışık sönük", 6: "Karanlık, aydınlatmasız", 7: "Karanlık, aydınlatma bilinmiyor", -1: "Bilinmiyor"},
    "road_type": {1: "Döner kavşak", 2: "Tek yönlü", 3: "Çift taşıt yolu", 6: "Tek taşıt yolu", 7: "Bağlantı yolu", 9: "Bilinmiyor", 12: "Tek yönlü / bağlantı yolu", -1: "Bilinmiyor"},
    "junction_detail": {0: "Kavşak dışında", 13: "T veya kademeli kavşak", 16: "Dört yol kavşağı", 17: "Çok kollu kavşak", 18: "Özel giriş", 19: "Diğer kavşak", 99: "Bilinmiyor", -1: "Bilinmiyor"},
    "urban_or_rural_area": {1: "Kentsel", 2: "Kırsal", 3: "Atanmamış", -1: "Bilinmiyor"},
}
FEATURES = ["weather_conditions", "road_surface_conditions", "speed_limit", "light_conditions", "road_type", "junction_detail", "urban_or_rural_area", "hour", "weekend"]
CATEGORICAL = [c for c in FEATURES if c != "speed_limit"]
REQUIRED = set(FEATURES[:7]) | {"collision_severity", "date", "time", "latitude", "longitude"}


def read_csv(source):
    if isinstance(source, bytes):
        source = BytesIO(source)
    df = pd.read_csv(source, low_memory=False, encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower()
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError("Eksik sütunlar: " + ", ".join(sorted(missing)))
    return df


def prepare(raw):
    df = raw.copy()
    stats = {"Ham kayıt": len(df), "Eksik hücre": int(df.isna().sum().sum())}
    before = len(df)
    id_col = next((c for c in ["collision_index", "accident_index"] if c in df), None)
    df = df.drop_duplicates(subset=[id_col] if id_col else None)
    stats["Tekrar"] = before - len(df)
    for col in ["latitude", "longitude", "collision_severity", "speed_limit", *LABELS]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "police_force" in df:
        df["police_force"] = pd.to_numeric(df["police_force"], errors="coerce")
    stats["Kodlanmış eksik / bilinmeyen hücre"] = int(sum(
        df[col].isin([-1, 99]).sum() for col in [*LABELS, "speed_limit"]))
    valid = df.latitude.between(49, 61.5) & df.longitude.between(-9, 3)
    stats["Geçersiz / eksik koordinat"] = int((~valid).sum())
    df = df.loc[valid].copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df = df.loc[df.date.notna() & df.collision_severity.isin([1, 2, 3])].copy()
    hour = pd.to_numeric(df.time.astype(str).str.extract(r"^(\d{1,2}):")[0], errors="coerce")
    df["hour"] = hour.where(hour.between(0, 23)).fillna(-1).astype(int).astype(str)
    df["weekend"] = np.where(df.date.dt.day_of_week >= 5, "Hafta sonu", "Hafta içi")
    df["month"] = df.date.dt.to_period("M").astype(str)
    df["speed_limit"] = df.speed_limit.where(df.speed_limit.between(5, 80))
    for col, mapping in LABELS.items():
        df[col + "_label"] = df[col].map(mapping).fillna("Bilinmiyor")
    for col in CATEGORICAL:
        df[col] = df[col].fillna(-1).astype(str) if col not in ("hour", "weekend") else df[col].astype(str)
    stats["Temiz kayıt"] = len(df)
    stats["Toplam çıkarılan"] = stats["Ham kayıt"] - len(df)
    return df.reset_index(drop=True), stats


def feature_labels(df):
    out = df[FEATURES].copy()
    for col in LABELS:
        if col in FEATURES:
            out[col] = df[col + "_label"]
    return out


def export_frame(df):
    cols = ["collision_index", "date", "time", "latitude", "longitude", "collision_severity", *FEATURES,
            *[c + "_label" for c in LABELS]]
    return df[[c for c in cols if c in df]].copy()
