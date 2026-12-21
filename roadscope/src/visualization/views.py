import json
import time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.classification.training import (CLASS_NAMES, MODEL_DIR, NAMES, REPORT_DIR, evaluate,
                                     load_model, make_model, split_data, train_models)
from src.association.rules import mine_rules
from src.clustering.analysis import kmeans_analysis, single_linkage
from src.preprocessing.data import CATEGORICAL, FEATURES, LABELS, export_frame, feature_labels
from src.visualization.charts import (COLORS, confusion_chart, density_chart, leaflet,
                                      line_dendrogram, severity_chart, style)
from src.visualization import theme

TITLES = {
    "weather_conditions": "Hava", "road_surface_conditions": "Yol yüzeyi", "speed_limit": "Hız sınırı",
    "light_conditions": "Aydınlatma", "road_type": "Yol tipi", "junction_detail": "Kavşak",
    "urban_or_rural_area": "Alan", "hour": "Saat", "weekend": "Gün türü",
}
REGIONS = json.loads((REPORT_DIR.parent / "data/police_forces.json").read_text(encoding="utf-8"))


def chart(fig):
    st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})


def heading(kicker, title, desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{desc}</p></div>',
                unsafe_allow_html=True)


def overview(df):
    first, last = df.date.min().year, df.date.max().year
    years = str(first) if first == last else f"{first}–{last}"
    theme.overview_hero(years, len(df))
    theme.stat_cards(df)
    theme.section("Kaza dağılımları", "Şiddet, zaman ve hava koşullarına göre kayıtlar")
    a, b = st.columns([.85, 1.6])
    with a, st.container(border=True):
        st.markdown("**Şiddet dağılımı**")
        chart(severity_chart(df))
    with b, st.container(border=True):
        st.markdown("**Aylık kayıtlar**")
        monthly = df.groupby("month").size().reset_index(name="Kayıt")
        fig = px.area(monthly, x="month", y="Kayıt", markers=True, labels={"month": "Ay"},
                      color_discrete_sequence=[COLORS[2]])
        fig.update_traces(fillcolor="rgba(25,185,178,.16)", line=dict(width=2.5))
        chart(style(fig))
    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown("**Saatlere göre dağılım**")
        hourly = df.groupby("hour").size().rename_axis("Saat").reset_index(name="Kayıt")
        hourly["Saat"] = hourly["Saat"].astype(int)
        hourly = hourly.sort_values("Saat")
        chart(style(px.bar(hourly, x="Saat", y="Kayıt", color_discrete_sequence=[COLORS[3]])))
    with b, st.container(border=True):
        st.markdown("**Hava koşulları**")
        weather = df.weather_conditions_label.value_counts().rename_axis("Hava").reset_index(name="Kayıt")
        chart(style(px.bar(weather, x="Kayıt", y="Hava", orientation="h", color_discrete_sequence=[COLORS[2]])))
    theme.section("Coğrafi yoğunluk", "Harita 15.000 kayda kadar örneklem kullanır. Yoğunluk, kaza olasılığını göstermez.")
    with st.container(border=True):
        chart(density_chart(df))


def map_view(df):
    heading("SPATIAL EXPLORER  /  02", "Kaza Haritası", "Bölge, tarih ve şiddet üzerinden kayıtları inceleyin.")
    a, b, c = st.columns(3)
    with a:
        region = "Tümü"
        if "police_force" in df:
            codes = sorted(df.police_force.dropna().unique())
            choices = {f"{REGIONS.get(str(int(v)), str(v))} ({int(v)})": v for v in codes}
            region = st.selectbox("Polis bölgesi", ["Tümü", *choices])
            if region != "Tümü":
                df = df[df.police_force == choices[region]]
        else:
            st.caption("Bu dosyada polis bölgesi bulunmuyor.")
    with b:
        severity = st.multiselect("Kaza şiddeti", list(LABELS["collision_severity"].values()),
                                  default=list(LABELS["collision_severity"].values()))
    with c:
        mode = st.selectbox("Harita görünümü", ["Noktalar", "Yoğunluk"])
    dates = st.date_input("Tarih aralığı", value=(df.date.min().date(), df.date.max().date()),
                          min_value=df.date.min().date(), max_value=df.date.max().date())
    if len(dates) == 2:
        df = df[df.date.between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))]
    df = df[df.collision_severity_label.isin(severity)]
    st.caption(f"{len(df):,} kayıt · Noktalarda en çok 2.500, yoğunlukta 10.000 kayıt gösterilir.")
    if df.empty:
        st.info("Filtrelerle eşleşen kayıt yok.")
    else:
        components.html(leaflet(df, mode), height=580)


def dataset_view(df):
    heading("DATA CATALOG  /  03", "Veri Seti", "Temizlenmiş STATS19 kayıtlarını ve alan açıklamalarını inceleyin.")
    st.metric("Kullanılabilir kayıt", f"{len(df):,}")
    st.dataframe(df[["date", "time", "latitude", "longitude", "weather_conditions_label",
                     "road_surface_conditions_label", "speed_limit", "collision_severity_label"]],
                 width='stretch', height=350)
    with st.expander("Kod sözlüğü", expanded=True):
        col = st.selectbox("Alan", list(LABELS))
        st.dataframe(pd.DataFrame(list(LABELS[col].items()), columns=["Kod", "Anlam"]),
                     hide_index=True, width='stretch')
    st.markdown("[DfT açık veri ve resmî veri sözlüğü](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data)")


def preprocessing_view(df, stats):
    heading("DATA QUALITY  /  04", "Veri Ön İşleme", "Kayıt doğrulama ve özellik üretimi adımlarının özeti.")
    a, b, c = st.columns(3)
    a.metric("Ham kayıt", f"{stats['Ham kayıt']:,}")
    b.metric("Temiz kayıt", f"{stats['Temiz kayıt']:,}")
    c.metric("Çıkarılan", f"{stats['Toplam çıkarılan']:,}")
    st.dataframe(pd.DataFrame(stats.items(), columns=["Kontrol", "Adet"]), hide_index=True, width='stretch')
    st.subheader("Üretilen özellikler")
    st.write("Tarih ve saat doğrulanır. Saat ve hafta sonu bilgisi çıkarılır. Kodlar sözlükle çevrilir. "
             "Model boru hattı kategorileri tek-sıcak kodlar, hızı eğitim verisiyle doldurur ve ölçeklendirir.")
    st.dataframe(feature_labels(df).head(12), width='stretch')
    if st.button("Temiz CSV çıktısını hazırla"):
        st.session_state.processed_csv = export_frame(df).to_csv(index=False).encode("utf-8-sig")
    if "processed_csv" in st.session_state:
        st.download_button("Temiz CSV indir", st.session_state.processed_csv, "collisions_clean.csv", "text/csv")


@st.cache_resource
def cached_model(name):
    return load_model(name)


def available_models(default):
    if "run_models" in st.session_state:
        return st.session_state.run_models
    if default:
        return {name: None for name in NAMES
                if (MODEL_DIR / (name.replace(" ", "_") + ".joblib")).exists()}
    return {}


def results_for(default):
    if "run_results" in st.session_state:
        return st.session_state.run_results
    path = REPORT_DIR / "comparison.json"
    return json.loads(path.read_text(encoding="utf-8")) if default and path.exists() else None


def training_control(df, default):
    with st.expander("Modelleri eğit / yeniden eğit"):
        st.caption("Tüm algoritmalar aynı tarih ayrımını ve aynı 12.000 eğitim / 4.000 test örneklemini kullanır. "
                   "Daha küçük veri setlerinde mevcut kayıtlar kullanılır.")
        if st.button("Yedi modeli eğit"):
            bar = st.progress(0, text="Eğitim başlıyor")
            result, models = train_models(df, save=False, retain=True,
                progress=lambda i, n, name: bar.progress(i/n, text=f"{name} tamamlandı"))
            st.session_state.run_models = models
            st.session_state.run_results = result
            st.success("Modeller bu oturum için hazır.")
            st.rerun()


def prediction_view(df, default):
    heading("SEVERITY CLASSIFIER  /  05", "Kaza Şiddeti Tahmini",
            "Kayıtlı bir kazanın yol ve zaman koşullarına göre şiddet sınıfını tahmin edin.")
    training_control(df, default)
    models = available_models(default)
    if not models:
        st.info("Önce yukarıdaki bölümden modelleri eğitin.")
        return
    with st.form("prediction"):
        name = st.selectbox("Algoritma", list(models))
        values = {}
        a, b = st.columns(2)
        for i, col in enumerate(CATEGORICAL):
            with (a if i % 2 == 0 else b):
                if col == "hour":
                    values[col] = str(st.slider("Saat", 0, 23, 12))
                elif col == "weekend":
                    values[col] = st.selectbox("Gün türü", ["Hafta içi", "Hafta sonu"])
                else:
                    values[col] = st.selectbox(TITLES[col], list(dict.fromkeys(LABELS[col].values())),
                                               index=1 if col == "weather_conditions" else 0)
        values["speed_limit"] = st.select_slider("Hız sınırı (mph)", options=[10, 20, 30, 40, 50, 60, 70], value=30)
        submitted = st.form_submit_button("Şiddeti tahmin et", type="primary")
    if submitted:
        X = pd.DataFrame([values])[FEATURES]
        model = models[name] if models[name] is not None else cached_model(name)
        pred = int(model.predict(X)[0])
        st.success(f"Tahmin edilen şiddet · {CLASS_NAMES[pred]}")
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            chart(style(px.bar(x=CLASS_NAMES, y=probs, labels={"x": "Şiddet", "y": "Olasılık"},
                               color_discrete_sequence=[COLORS[2]]), 250))
    st.caption("Eğitim amaçlı model tahminidir. Kaza gerçekleşme olasılığını hesaplamaz.")


def clustering_view(df):
    heading("SPATIAL CLUSTERING  /  06", "Bölge Kümeleme",
            "British National Grid üzerinde mekânsal kümeleri karşılaştırın.")
    a, b = st.columns(2)
    method = a.selectbox("Yöntem", ["K-Means", "Single Linkage"])
    k = b.slider("Küme sayısı", 2, 8, 4)
    st.caption("K-Means en çok 10.000, Single Linkage en çok 800 rastgele kayıt kullanır. "
               "Koordinatlar EPSG:27700 metre sistemine dönüştürülür.")
    if st.button("Kümeleri hesapla", type="primary"):
        try:
            with st.spinner("Mekânsal analiz hesaplanıyor"):
                if method == "K-Means":
                    sample, centers, elbow, score = kmeans_analysis(df, k)
                    result = (method, k, sample, centers, elbow, score)
                else:
                    sample, z = single_linkage(df, k)
                    result = (method, k, sample, [], z, None)
                st.session_state.cluster_result = result
        except ValueError as exc:
            st.error(str(exc))
    result = st.session_state.get("cluster_result")
    if not result or result[:2] != (method, k):
        return
    _, _, sample, centers, extra, score = result
    st.metric("Analiz edilen kayıt", f"{len(sample):,}")
    if method == "K-Means":
        st.metric("Silhouette", f"{score:.3f}")
        chart(style(px.line(pd.DataFrame(extra), x="k", y="inertia", markers=True,
                            labels={"inertia": "Kare uzaklık toplamı", "k": "Küme sayısı"})))
        st.dataframe(pd.DataFrame(centers), hide_index=True)
    else:
        st.caption("Dendrogram son 35 dal ile özetlenmiştir. Aynı birleşme uzaklıklarında küme sayısı daha az olabilir.")
        chart(line_dendrogram(extra))
    components.html(leaflet(sample, centers=centers), height=540)
    st.caption("Kayıt yoğunluğu yolun kaza yapma olasılığını göstermez.")


def association_view(df):
    heading("ASSOCIATION MINING  /  07", "Birliktelik Analizi",
            "Apriori ile kaza koşullarında birlikte görülen kategorileri bulun.")
    a, b, c = st.columns(3)
    support = a.slider("Minimum support", .01, .30, .03, .01)
    confidence = b.slider("Minimum confidence", .1, 1.0, .5, .05)
    lift = c.slider("Minimum lift", .5, 5.0, 1.0, .1)
    key = (support, confidence, lift)
    st.caption("En çok 20.000 kayıtlık sabit örneklem ve en fazla 3 öğeli birliktelikler kullanılır.")
    if st.button("Kuralları hesapla", type="primary"):
        with st.spinner("Apriori çalışıyor"):
            rules, n = mine_rules(df, support, confidence, lift)
            st.session_state.rule_result = (key, rules, n)
    result = st.session_state.get("rule_result")
    if not result or result[0] != key:
        return
    _, rules, n = result
    st.caption(f"{n:,} kayıt analiz edildi.")
    if rules.empty:
        st.info("Bu eşiklerde kural bulunamadı. Eşikleri düşürebilirsiniz.")
        return
    severity_only = st.checkbox("Sonucu şiddet olan kurallar", value=True)
    if severity_only:
        rules = rules[rules.consequents.str.startswith("Şiddet=")]
    if rules.empty:
        st.info("Şiddet sonucu içeren kural bulunamadı.")
        return
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    st.metric("Bulunan kural", len(rules))
    st.dataframe(rules[cols].head(200), hide_index=True, width='stretch')
    top = rules.head(15).copy()
    top["Kural"] = top.antecedents + " → " + top.consequents
    chart(style(px.scatter(top, x="support", y="confidence", size="lift", color="lift",
                           hover_name="Kural", color_continuous_scale="Teal"), 360))
    st.download_button("Kuralları CSV indir", rules[cols].to_csv(index=False).encode("utf-8-sig"),
                       "roadscope_rules.csv", "text/csv")
    st.caption("Birliktelikler nedensellik kanıtı sunmaz.")


ALGORITHM_INFO = {
    "ID3": ("Entropideki azalmayı en çok artıran kategorik özelliği seçer.",
            "H(S) = −Σ pᵢ log₂ pᵢ  ·  IG = H(S) − Σ (|Sᵥ| / |S|) H(Sᵥ)"),
    "C4.5": ("Bilgi kazancını bölünme bilgisine böler. Sürekli hız için eşik arar.",
             "Gain Ratio = Information Gain / Split Information"),
    "Gini": ("İkili bölünmelerde Gini safsızlığındaki azalmayı kullanır.",
             "Gini(S) = 1 − Σ pᵢ²"),
    "Twoing": ("İki alt grubun sınıf dağılımları arasındaki ayrımı ölçer.",
               "Twoing = (pL · pR / 4) · (Σ |pᵢL − pᵢR|)²"),
    "KNN": ("Ölçeklenmiş özelliklerde en yakın komşuların uzaklık ağırlıklı oyunu kullanır.",
            "d₂(x,y) = √Σ(xᵢ − yᵢ)²"),
    "Random Forest": ("Örneklem ve özellik rastgeleliğiyle birden çok karar ağacı eğitir.",
                      "ŷ = çoğunluk oyu {T₁(x), …, Tₘ(x)}"),
    "XGBoost": ("Ağaçları çok sınıflı kaybı azaltacak şekilde ardışık olarak ekler.",
                "Obj = Σ L(yᵢ, ŷᵢ) + Σ Ω(fₜ)"),
}


def laboratory_view(df):
    heading("ALGORITHM LAB  /  08", "Algoritma Laboratuvarı",
            "Parametreleri değiştirin, gerçek veride çalıştırın ve bölünmeleri inceleyin.")
    name = st.selectbox("Algoritma", list(ALGORITHM_INFO))
    desc, formula = ALGORITHM_INFO[name]
    st.write(desc)
    st.info(formula)
    params = {}
    if name in ("ID3", "C4.5", "Twoing", "Gini"):
        a, b = st.columns(2)
        params["max_depth"] = a.slider("Maksimum derinlik", 1, 10, 5)
        params["min_leaf"] = b.slider("Minimum yaprak", 10, 150, 40, 10)
    elif name == "KNN":
        params["n_neighbors"] = st.slider("Komşu sayısı", 3, 45, 15, 2)
        params["metric"] = st.selectbox("Uzaklık metriği", ["euclidean", "manhattan"])
    else:
        a, b = st.columns(2)
        params["n_estimators"] = a.slider("Ağaç sayısı", 20, 200, 100, 10)
        params["max_depth"] = b.slider("Maksimum derinlik", 2, 16, 4 if name == "XGBoost" else 12)
        if name == "XGBoost":
            params["learning_rate"] = st.slider("Öğrenme oranı", .01, .30, .08, .01)
    if st.button("Deneyi çalıştır", type="primary"):
        with st.spinner("Model eğitiliyor"):
            train, test, cutoff = split_data(df)
            X, Xt = feature_labels(train), feature_labels(test)
            y, yt = train.collision_severity.astype(int).to_numpy()-1, test.collision_severity.astype(int).to_numpy()-1
            if set(y) != {0, 1, 2}:
                st.error("Eğitimde üç şiddet sınıfı da gerekli.")
                return
            model = make_model(name, params)
            start = time.perf_counter()
            model.fit(X, y)
            elapsed = time.perf_counter()-start
            metrics = evaluate(yt, model.predict(Xt))
            st.session_state.lab_result = (name, metrics, elapsed, model)
    result = st.session_state.get("lab_result")
    if result and result[0] == name:
        _, metrics, elapsed, model = result
        a, b, c = st.columns(3)
        a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        b.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
        c.metric("Eğitim süresi", f"{elapsed:.2f} sn")
        if hasattr(model, "root_"):
            node = model.root_
            st.subheader("Kök bölünme adayları")
            st.write("Seçilen özellik", TITLES.get(node.feature, node.feature) or "Yaprak")
            if node.threshold is not None:
                st.write("Hız eşiği", node.threshold)
            if node.candidates:
                cand = pd.DataFrame(node.candidates)
                cand["Özellik"] = cand.feature.map(TITLES)
                chart(style(px.bar(cand, x="score", y="Özellik", orientation="h",
                                   hover_data=["gain", "threshold"], labels={"score": "Bölünme skoru"})))
        elif name in ("Gini", "Random Forest", "XGBoost"):
            estimator = model.named_steps["model"]
            pre = model.named_steps["preprocess"]
            if name == "Gini":
                tree = estimator.tree_
                left, right = tree.children_left[0], tree.children_right[0]
                if left >= 0:
                    feature = pre.get_feature_names_out()[tree.feature[0]]
                    st.write(f"Kök bölünmesi · {feature} ≤ {tree.threshold[0]:.3f}")
                    impurities = pd.DataFrame({"Düğüm": ["Ana", "Sol", "Sağ"],
                                               "Gini": [tree.impurity[0], tree.impurity[left], tree.impurity[right]]})
                    chart(style(px.bar(impurities, x="Düğüm", y="Gini")))
            imp = pd.DataFrame({"Özellik": pre.get_feature_names_out(), "Önem": estimator.feature_importances_})
            chart(style(px.bar(imp.nlargest(12, "Önem"), x="Önem", y="Özellik", orientation="h")))
        chart(confusion_chart(metrics["confusion_matrix"]))


def comparison_view(df, default):
    heading("MODEL BENCHMARK  /  09", "Algoritma Karşılaştırma",
            "Aynı tarih ayrımı ve örneklem üzerinde ölçülen sonuçlar.")
    training_control(df, default)
    result = results_for(default)
    if not result:
        st.info("Karşılaştırma için modelleri eğitin.")
        return
    split = result["split"]
    st.caption(f"Test başlangıcı {split['cutoff']} · Eğitim {split['train']:,} · Test {split['test']:,}")
    st.write("Sınıf dağılımı", pd.DataFrame({"Sınıf": CLASS_NAMES, "Eğitim": split["train_classes"],
                                         "Test": split["test_classes"]}))
    rows = [{"Algoritma": n, **{k: v for k, v in m.items() if k not in ("classes", "confusion_matrix")}}
            for n, m in result["models"].items()]
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width='stretch')
    chart(style(px.bar(table, x="Algoritma", y=["accuracy", "precision", "recall", "macro_f1"],
                       barmode="group", labels={"value": "Skor", "variable": "Metrik"}), 380))
    name = st.selectbox("Sınıf bazlı sonuç", list(result["models"]))
    metrics = result["models"][name]
    a, b = st.columns(2)
    with a:
        chart(confusion_chart(metrics["confusion_matrix"]))
    with b:
        st.dataframe(pd.DataFrame(metrics["classes"]), hide_index=True, width='stretch')


def reports_view(default):
    heading("EXPERIMENT REPORTS  /  10", "Raporlar", "Ölçülen deney sonuçlarını dışa aktarın.")
    result = results_for(default)
    if not result:
        st.info("Önce Algoritma Karşılaştırma ekranında modelleri eğitin.")
        return
    payload = json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8")
    rows = [{"algorithm": n, **{k: v for k, v in m.items() if k not in ("classes", "confusion_matrix")}}
            for n, m in result["models"].items()]
    st.download_button("Deney raporu JSON", payload, "roadscope_experiment.json", "application/json")
    st.download_button("Karşılaştırma CSV", pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                       "roadscope_comparison.csv", "text/csv")
    st.json(result["split"])
