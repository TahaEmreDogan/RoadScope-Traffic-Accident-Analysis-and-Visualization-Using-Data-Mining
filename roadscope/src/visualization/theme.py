from pathlib import Path

import streamlit as st

CSS = Path(__file__).with_name("theme.css")

BRAND_MARK = """<svg viewBox="0 0 40 40" fill="none" aria-hidden="true">
<path d="M9 31 17 9M23 31 31 9" stroke="currentColor" stroke-width="3.5" stroke-linecap="round"/>
<path d="m20 12-2 5m-2 6-2 5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
</svg>"""

HERO_MAP = """<svg class="hero-map" viewBox="0 0 420 200" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
<defs>
  <pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse" patternTransform="rotate(-12)">
    <path d="M24 0H0V24" fill="none" stroke="#8bd5da" stroke-opacity=".12" stroke-width="1"/>
  </pattern>
  <linearGradient id="route" x1="0" x2="1"><stop stop-color="#36c9c0" stop-opacity=".25"/>
    <stop offset="1" stop-color="#62f0d5"/></linearGradient>
</defs>
<rect width="420" height="200" fill="url(#grid)"/>
<g fill="none" stroke="#79b8c4" stroke-opacity=".22" stroke-width="1.5">
  <path d="M0 38 90 55 145 24 210 40 267 4M10 150 70 112 116 130 175 100 235 113 294 79 420 98"/>
  <path d="m60 0 18 58-8 54 30 88M170 0l-25 24 30 76-18 100M272 0l-5 38 27 41-14 58 45 63"/>
  <path d="M0 185 90 164 153 180 235 145 312 158 420 130M350 0l-17 60 27 54-15 86"/>
</g>
<path d="M0 166C54 147 83 147 120 121S172 82 215 92 267 107 301 74 368 47 420 19"
      fill="none" stroke="#1a918e" stroke-opacity=".25" stroke-width="14"/>
<path d="M0 166C54 147 83 147 120 121S172 82 215 92 267 107 301 74 368 47 420 19"
      fill="none" stroke="url(#route)" stroke-width="3.5" stroke-linecap="round"/>
<g fill="#5ce5cf" stroke="#123b50" stroke-width="2">
  <circle cx="120" cy="121" r="5"/><circle cx="301" cy="74" r="5"/>
</g>
<circle cx="215" cy="92" r="15" fill="#60ecd2" fill-opacity=".16"/>
<circle cx="215" cy="92" r="8" fill="#60ecd2" fill-opacity=".35"/>
<circle cx="215" cy="92" r="4.5" fill="#d1fff4"/>
</svg>"""

ICONS = {
    "total": '<path d="M5 20 10 4m4 16 5-16M12 6l-1 4m-1 4-1 4"/>',
    "serious": '<path d="M12 3 2.5 20h19L12 3Z"/><path d="M12 9v4m0 3v1"/>',
    "fatal": '<path d="M12 3 20 6v6c0 5-4 8-8 10-4-2-8-5-8-10V6l8-3Z"/><path d="M12 8v5m0 3v1"/>',
    "slight": '<path d="M4 13h4l2-6 4 11 2-5h4"/>',
}


def icon(name):
    return f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'


def install():
    st.markdown("<style>" + CSS.read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)


def brand():
    st.markdown(f'<div class="brand"><div class="brand-mark">{BRAND_MARK}</div>'
                '<div><div class="brand-name">RoadScope</div><div class="brand-caption">TRAFFIC ANALYTICS</div></div></div>',
                unsafe_allow_html=True)


def overview_hero(years, count):
    st.markdown(f"""
    <div class="overview-hero">
      {HERO_MAP}
      <div class="hero-content">
        <div class="hero-tag"><span class="status-dot"></span> STATS19 · {years}</div>
        <h1>Genel Bakış</h1>
        <p>Birleşik Krallık trafik kazalarının veriye dayalı görünümü.</p>
        <div class="hero-meta"><span>◈</span> {count:,} kayıt analiz için hazır</div>
      </div>
    </div>""".replace(f"{count:,}", f"{count:,}".replace(",", ".")), unsafe_allow_html=True)


def stat_cards(df):
    total = len(df)
    metrics = [
        ("total", "Kayıtlı kaza", total, "Tüm kayıtlar", "#128b91"),
        ("serious", "Ağır kaza", int((df.collision_severity == 2).sum()), "Şiddet sınıfı 2", "#bf762b"),
        ("fatal", "Ölümlü kaza", int((df.collision_severity == 1).sum()), "Şiddet sınıfı 1", "#d25550"),
        ("slight", "Hafif kaza", int((df.collision_severity == 3).sum()), "Şiddet sınıfı 3", "#387bb6"),
    ]
    cols = st.columns(4, gap="medium")
    for col, (key, label, value, note, color) in zip(cols, metrics):
        pct = value / total * 100 if total else 0
        amount = f"{value:,}".replace(",", ".")
        with col:
            st.markdown(f"""
            <div class="stat-card" style="--accent:{color}">
              <div class="stat-top"><span class="stat-icon">{icon(key)}</span><span class="stat-share">%{pct:.1f}</span></div>
              <div class="stat-value">{amount}</div><div class="stat-label">{label}</div>
              <div class="stat-track"><span style="width:{pct:.2f}%"></span></div>
              <div class="stat-note">{note}</div>
            </div>""", unsafe_allow_html=True)


def section(title, subtitle):
    st.markdown(f'<div class="section-heading"><div>{title}</div><p>{subtitle}</p></div>', unsafe_allow_html=True)
