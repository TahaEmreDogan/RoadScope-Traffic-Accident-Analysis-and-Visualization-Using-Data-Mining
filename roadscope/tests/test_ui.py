from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_navigation():
    app = Path(__file__).resolve().parents[1] / "app.py"
    ui = AppTest.from_file(str(app), default_timeout=90).run()
    assert not ui.exception
    for page in ["Kaza Haritası", "Veri Seti", "Veri Ön İşleme", "Kaza Şiddeti Tahmini",
                 "Bölge Kümeleme", "Birliktelik Analizi", "Algoritma Laboratuvarı",
                 "Algoritma Karşılaştırma", "Raporlar"]:
        ui.radio[0].set_value(page).run()
        assert not ui.exception, f"{page}: {ui.exception}"


def test_interactive_runs():
    app = Path(__file__).resolve().parents[1] / "app.py"
    ui = AppTest.from_file(str(app), default_timeout=120).run()
    for page, button in [("Kaza Şiddeti Tahmini", "Şiddeti tahmin et"),
                         ("Bölge Kümeleme", "Kümeleri hesapla"),
                         ("Birliktelik Analizi", "Kuralları hesapla"),
                         ("Algoritma Laboratuvarı", "Deneyi çalıştır")]:
        ui.radio[0].set_value(page).run()
        next(b for b in ui.button if b.label == button).click().run()
        assert not ui.exception, f"{page}: {ui.exception}"
