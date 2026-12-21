# RoadScope

**Traffic Accident Analysis and Visualization Using Data Mining**

DfT STATS19 kayıtlarıyla trafik kazalarının şiddetini, mekânsal dağılımını ve koşullar arasındaki birliktelikleri inceleyen Türkçe Streamlit uygulaması.

## Kurulum

Python 3.12 kullanın. Komutları `roadscope` klasöründe çalıştırın.

Windows PowerShell

```powershell
cd roadscope
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

macOS / Linux

```bash
cd roadscope
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

Tarayıcıda terminalde gösterilen adresi açın. Harita karoları için internet bağlantısı gerekir.

## Veri

- [DfT Road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data)
- [2024 Collision CSV](https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2024.csv)
- Resmî veri sözlüğü `data/raw/dft_data_guide.xlsx` içindeki `2024_code_list` sayfasındadır. Kod eşlemeleri `src/preprocessing/data.py` içinde Türkçeleştirilmiştir.
- Veriler Open Government Licence v3.0 kapsamındadır. Kaynak Department for Transport, Crown copyright.

2024 dosyası `data/raw/collisions_2024.csv` içinde bulunur. Sol menüden başka bir 2024 biçimli Collision CSV yüklenebilir. Gerekli sütunlar `date`, `time`, `latitude`, `longitude`, `collision_severity`, `weather_conditions`, `road_surface_conditions`, `speed_limit`, `light_conditions`, `road_type`, `junction_detail`, `urban_or_rural_area` alanlarıdır. Eski sütun biçimleri için resmî sözlükteki dönüşüm sayfasına bakın. Veri yoksa uygulamadaki indirme düğmesini veya CSV yüklemeyi kullanın.

2024 dosyasında 100.927 kayıt vardır. Şiddet kodları 1 ölümlü, 2 ağır, 3 hafiftir. Hava kodları 1 açık, 2 yağmur, 3 kar, 4 açık ve kuvvetli rüzgâr, 5 yağmur ve kuvvetli rüzgâr, 6 kar ve kuvvetli rüzgâr, 7 sis, 8 diğer, 9 bilinmiyor anlamına gelir. Yol yüzeyi 1 kuru, 2 ıslak, 3 kar, 4 buz, 5 su baskını, 6 yağ/dizel, 7 çamur, 9 bilinmiyor olarak kodlanır. Diğer alanlar Veri Seti ekranında görülebilir.

Yalnız Collision tablosu kullanılır. Gerekirse Vehicles ve Casualties tabloları `collision_index` üzerinden ilişkilendirilebilir. Yaralı, ölüm ve araç sayıları model girdilerine alınmaz.

## İşleyiş

- Tekrarlanan kayıt kimlikleri, geçersiz koordinatlar, tarih ve şiddet değerleri kontrol edilir. Saat ve hafta sonu özellikleri çıkarılır. Bilinmeyen kodlar ayrı kategori olarak tutulur.
- Model girdileri hava, yüzey, hız sınırı, ışık, yol tipi, kavşak, kentsel/kırsal alan, saat ve gün türüdür. Scikit-learn boru hattı kategorileri tek-sıcak kodlar, hızı medyanla doldurup ölçeklendirir. Boru hattı yalnız eğitim verisinde eğitilir.
- ID3 entropi ve bilgi kazancıyla kategorik dallar seçer. C4.5 uygulaması bilgi kazancı oranı, ortalama kazanç filtresi ve hız için sürekli eşikler kullanır. Her iki ağaç derinlik ve minimum düğüm boyutuyla sınırlandırılır. C4.5 uygulamasında sonradan budama ve eksik değerlerin kesirli dağıtımı bulunmaz.
- Gini, scikit-learn ikili ağacıdır. Twoing, sınıf dağılımlarına göre ikili bölünmeleri puanlar. En fazla 10 farklı kategoride tüm ikili ayrımlar değerlendirilir. Daha yüksek kardinalitede sınıf ortalamasına göre sıralı ayrımlar denenir.
- KNN uzaklık ağırlıklı oy kullanır. Random Forest ve XGBoost çok sınıflı modellerdir. Laboratuvarda parametreler değiştirilip deney çalıştırılabilir.
- K-Means ve Single Linkage, EPSG:27700 British National Grid metre koordinatlarında çalışır. K-Means en fazla 10.000, Single Linkage en fazla 800 kayıt kullanır. Silhouette en fazla 1.500 kayıtla hesaplanır. Single Linkage zincirlenmeye duyarlıdır.
- Apriori en fazla 20.000 kayıtta, en fazla üç öğeli birlikteliklerden kurallar üretir. Support, confidence ve lift eşikleri değiştirilebilir.

Harita nokta görünümü en fazla 2.500 kayıt, yoğunluk görünümü 10.000 kayıt kullanır. Harita ve kümeleme yoğunlukları kaza gerçekleşme olasılığını ölçmez. Model, kaydedilmiş kazaların şiddetini sınıflandırır. Birliktelikler nedensellik kanıtlamaz.

## Deneyler

Hazır modeller ve ölçümler `models/` ve `reports/` altındadır. Kaynak dosya özeti raporda saklanır. Varsayılan deneyde tarihe göre ayrım 20 Ekim 2024, eğitim örneklemi 12.000, test örneklemi 4.000 kayıttır. Aynı sabit rastgele örneklemler tüm algoritmalarda kullanılır. Testte 64 ölümlü, 904 ağır ve 3.032 hafif kayıt vardır.

| Algoritma | Accuracy | Macro F1 |
|---|---:|---:|
| ID3 | 0,739 | 0,293 |
| C4.5 | 0,745 | 0,306 |
| Gini | 0,758 | 0,290 |
| Twoing | 0,758 | 0,287 |
| KNN | 0,697 | 0,322 |
| Random Forest | 0,537 | 0,337 |
| XGBoost | 0,758 | 0,288 |

Sınıf dengesizliği nedeniyle accuracy tek başına yeterli değildir. Sınıf bazlı precision, recall, F1 ve karışıklık matrisleri karşılaştırma ekranında ve JSON raporunda bulunur. Süreler donanıma göre değişir. Sonuçlar eğitim amaçlıdır.

Yeniden eğitim

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe train.py --export-processed
.\.venv\Scripts\python.exe train.py --train-limit 0 --test-limit 0
```

Son komut tüm tarih ayrımını kullanır ve özellikle KNN için uzun sürebilir. `--export-processed` temiz CSV çıktısını yazar. `--csv dosya.csv` ile başka veri kullanılabilir. CLI eğitimi `models/` ve `reports/` çıktılarını yeniler. Arayüzde yüklenen CSV için eğitim oturum belleğinde tutulur. Raporlar ekranından CSV ve JSON indirilebilir. Joblib dosyalarını yalnız güvenilir yerel kaynaklardan yükleyin.

## Testler

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Testler safsızlık formüllerini, ağaç bölünmelerini, zaman ayrımını, temizlemeyi, projeksiyonu, kümelemeyi, Apriori'yi, yedi modelin eğitimini ve Streamlit ekranlarını kontrol eder.

## Dosya düzeni

```
app.py                       Streamlit giriş ve ekran yönlendirme
train.py                     Tekrarlanabilir model eğitimi
data/raw/                    DfT CSV ve sözlük
data/processed/              İşlenmiş veri çıktıları için dizin
src/preprocessing/          Veri doğrulama ve özellik üretimi
src/algorithms/             Öğretici ağaçlar
src/classification/         Model eğitimi
src/clustering/             K-Means ve Single Linkage
src/geospatial/             Koordinat dönüşümü
src/evaluation/             Sınıflandırma metrikleri
src/association/            Apriori
src/visualization/          Grafikler ve ekranlar
models/                     Eğitilmiş modeller
reports/                    CSV ve JSON deney sonuçları
tests/                      Birim ve arayüz testleri
```
