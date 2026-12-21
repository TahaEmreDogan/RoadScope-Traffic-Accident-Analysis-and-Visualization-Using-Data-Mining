import html

import folium
from folium.plugins import HeatMap
import plotly.express as px
import plotly.graph_objects as go

from src.evaluation.metrics import CLASS_NAMES

COLORS = ["#f26b61", "#f5a54d", "#19b9b2", "#52a9e8", "#837bd5", "#536b86"]
SEVERITY = {"Ölümlü": COLORS[0], "Ağır": COLORS[1], "Hafif": COLORS[2]}


def style(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=12, r=12, t=14, b=12),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, Arial, sans-serif", color="#35465b", size=12),
                      colorway=COLORS, legend=dict(orientation="h", y=-.18, x=0))
    fig.update_xaxes(gridcolor="#e5ebf1", zeroline=False)
    fig.update_yaxes(gridcolor="#e5ebf1", zeroline=False)
    return fig


def severity_chart(df):
    counts = df.collision_severity_label.value_counts().rename_axis("Şiddet").reset_index(name="Kayıt")
    return style(px.pie(counts, names="Şiddet", values="Kayıt", hole=.68,
                        color="Şiddet", color_discrete_map=SEVERITY))


def density_chart(df):
    sample = df.sample(min(15000, len(df)), random_state=42)
    fig = px.density_map(sample, lat="latitude", lon="longitude", radius=12, zoom=4.3,
                         center=dict(lat=54.5, lon=-3), map_style="open-street-map",
                         color_continuous_scale=["#bceeea", "#19b9b2", "#1677ad", "#f5a54d", "#f26b61"])
    fig.update_layout(coloraxis_showscale=False)
    return style(fig, 380)


def leaflet(df, mode="Noktalar", centers=None):
    m = folium.Map(location=[54.5, -3], zoom_start=5, tiles="OpenStreetMap")
    if mode == "Yoğunluk":
        sample = df.sample(min(10000, len(df)), random_state=42)
        HeatMap(sample[["latitude", "longitude"]].values.tolist(), radius=9, blur=12).add_to(m)
    else:
        sample = df.sample(min(2500, len(df)), random_state=42)
        for _, row in sample.iterrows():
            if "cluster" in row:
                color = COLORS[int(row.cluster) % len(COLORS)]
                content = f"Küme {int(row.cluster) + 1}"
            else:
                color = SEVERITY.get(row.collision_severity_label, "#536b86")
                items = [("Tarih", str(row.date.date())), ("Saat", row.time),
                         ("Hava", row.weather_conditions_label), ("Yol", row.road_surface_conditions_label),
                         ("Hız", f"{row.speed_limit:g} mph" if row.speed_limit == row.speed_limit else "Bilinmiyor"),
                         ("Şiddet", row.collision_severity_label)]
                content = "<br>".join(f"<b>{k}</b> {html.escape(str(v))}" for k, v in items)
            folium.CircleMarker([row.latitude, row.longitude], radius=4, color=color, fill=True,
                                fill_opacity=.72, weight=1, popup=folium.Popup(content, max_width=260)).add_to(m)
    for c in centers or []:
        folium.Marker([c["latitude"], c["longitude"]], tooltip=f"Küme merkezi {int(c['cluster'])+1}",
                      icon=folium.Icon(color="darkblue", icon="star")).add_to(m)
    return m.get_root().render()


def confusion_chart(matrix):
    fig = go.Figure(go.Heatmap(z=matrix, x=CLASS_NAMES, y=CLASS_NAMES, colorscale="Teal",
                              text=matrix, texttemplate="%{text}", showscale=False))
    fig.update_layout(xaxis_title="Tahmin", yaxis_title="Gerçek")
    return style(fig, 330)


def line_dendrogram(z):
    from scipy.cluster.hierarchy import dendrogram
    d = dendrogram(z, no_plot=True, truncate_mode="lastp", p=35)
    fig = go.Figure()
    for x, y in zip(d["icoord"], d["dcoord"]):
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#168f9e", width=1.5),
                                 showlegend=False, hoverinfo="skip"))
    fig.update_layout(yaxis_title="Mesafe (m)", xaxis_title="Birleşme dalları")
    return style(fig, 340)
