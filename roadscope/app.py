import hashlib
from pathlib import Path

import requests
import streamlit as st

from src.preprocessing.data import CSV_URL, DEFAULT_CSV, SOURCE_URL, prepare, read_csv
from src.classification.training import REPORT_DIR
from src.visualization import theme, views

st.set_page_config(page_title="RoadScope | Trafik Analitiği", page_icon="◈", layout="wide",
                   initial_sidebar_state="expanded")

theme.install()


PAGES = ["Genel Bakış", "Kaza Haritası", "Veri Seti", "Veri Ön İşleme", "Kaza Şiddeti Tahmini",
         "Bölge Kümeleme", "Birliktelik Analizi", "Algoritma Laboratuvarı", "Algoritma Karşılaştırma", "Raporlar"]


@st.cache_data(show_spinner="Veri hazırlanıyor")
def default_data(path, modified):
    data, stats = prepare(read_csv(path))
    return data, stats, hashlib.sha256(Path(path).read_bytes()).hexdigest()


@st.cache_data(show_spinner="CSV hazırlanıyor")
def uploaded_data(content):
    return prepare(read_csv(content))


with st.sidebar:
    theme.brand()
    st.markdown('<div class="nav-label">ÇALIŞMA ALANI</div>', unsafe_allow_html=True)
    page = st.radio("Sayfalar", PAGES, format_func=lambda p: f"{PAGES.index(p)+1:02d}   {p}",
                    label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="nav-label">VERİ KAYNAĞI</div>', unsafe_allow_html=True)
    source = st.selectbox("Veri kaynağı", ["DfT · 2024", "CSV yükle"], label_visibility="collapsed")
    upload = st.file_uploader("STATS19 CSV", type=["csv"]) if source == "CSV yükle" else None
    st.caption("Department for Transport · STATS19")
    st.markdown(f"[Resmî veri kaynağı]({SOURCE_URL})")

if source == "DfT · 2024" and not DEFAULT_CSV.exists():
    st.warning("Yerel 2024 CSV bulunamadı. Resmî dosyayı indirin veya sol menüden CSV yükleyin.")
    if st.button("DfT 2024 CSV indir"):
        try:
            response = requests.get(CSV_URL, timeout=90)
            response.raise_for_status()
            read_csv(response.content)
            DEFAULT_CSV.parent.mkdir(parents=True, exist_ok=True)
            DEFAULT_CSV.write_bytes(response.content)
            st.rerun()
        except (requests.RequestException, ValueError, OSError) as exc:
            st.error(f"İndirme başarısız. CSV yükleme seçeneğini kullanın. {exc}")
    st.stop()
if source == "CSV yükle" and upload is None:
    st.info("Başlamak için STATS19 Collision CSV dosyasını yükleyin.")
    st.stop()

try:
    if source == "DfT · 2024":
        key = f"default:{DEFAULT_CSV.stat().st_mtime_ns}"
        df, stats, digest = default_data(str(DEFAULT_CSV), DEFAULT_CSV.stat().st_mtime_ns)
        report = REPORT_DIR / "comparison.json"
        import json
        is_default = report.exists() and json.loads(report.read_text(encoding="utf-8")).get("source_sha256") == digest
    else:
        content = upload.getvalue()
        key = hashlib.sha256(content).hexdigest()
        df, stats = uploaded_data(content)
        is_default = False
except (ValueError, OSError, UnicodeError) as exc:
    st.error(f"CSV okunamadı: {exc}")
    st.stop()
if df.empty:
    st.warning("Geçerli koordinat, tarih ve şiddet içeren kayıt bulunamadı.")
    st.stop()
if st.session_state.get("dataset_key") != key:
    for field in ("run_models", "run_results", "cluster_result", "rule_result", "lab_result", "processed_csv"):
        st.session_state.pop(field, None)
    st.session_state.dataset_key = key

if page == PAGES[0]:
    views.overview(df)
elif page == PAGES[1]:
    views.map_view(df)
elif page == PAGES[2]:
    views.dataset_view(df)
elif page == PAGES[3]:
    views.preprocessing_view(df, stats)
elif page == PAGES[4]:
    views.prediction_view(df, is_default)
elif page == PAGES[5]:
    views.clustering_view(df)
elif page == PAGES[6]:
    views.association_view(df)
elif page == PAGES[7]:
    views.laboratory_view(df)
elif page == PAGES[8]:
    views.comparison_view(df, is_default)
else:
    views.reports_view(is_default)
