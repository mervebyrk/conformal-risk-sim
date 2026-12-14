# 🛡️ conformal-risk-sim

🇬🇧 [English](README.md) | 🇹🇷 **Türkçe**

[![CI](https://github.com/mervebyrk/conformal-risk-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/mervebyrk/conformal-risk-sim/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Leakage Gate: ml-leakcheck](https://img.shields.io/badge/leakage%20gate-ml--leakcheck-brightgreen.svg)](https://github.com/mervebyrk/ml-leakcheck)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **AUC 0.98 tek başına yetmez:** Gerçek bankacılık/fintek fraud sistemlerinde karar eşiğini sadece F1/AUC'ye göre değil; **finansal maliyet matrisi**, **günlük/saatlik analist inceleme kapasitesi** ve **istatistiksel kapsama garantili Conformal Prediction** ile optimize eden, belirsiz vakaları **SHAP Gerekçe Kartı** ile insan incelemesine (**Human-in-the-Loop / HITL**) yönlendiren açık kaynak karar simülatörü.

---

## 💡 Proje Ne Çözer? (Basit Özet)

Klasik makine öğrenmesi projeleri genellikle tek bir eşikle (`threshold = 0.50`) biter: *"Olasılık 0.50'nin üzerindeyse engelle, altındaysa onayla."* Gerçek iş dünyasında bu yaklaşım 3 sebepten yetersizdir:

1. **Asimetrik Maliyet:** Bir dolandırıcılığı kaçırmak (False Negative — ör. **1.500 EUR / 4.500 TL**) ile meşru müşteriyi yanlışlıkla engellemenin (False Positive — ör. **120 EUR / 350 TL**) zararı çok farklıdır.
2. **Belirsizlik Yönetimi:** Model bazı işlemlerden %99 emindir, bazılarında ise kararsız kalır. Kararsız vakaları körü körüne otomatik onaylamak veya engellemek yerine **istatistiksel garantiyle** ayırmak gerekir.
3. **Sınırlı İnsan Kapasitesi:** Operasyon ekibi her saat/gün yalnızca belirli sayıda vakayı inceleyebilir.

**`conformal-risk-sim` karar akışını 3 bölgeye böler:**

```mermaid
flowchart LR
    A["İşlem Akışı (Temporal Replay)"] --> B["Model Olasılığı p(fraud | x)"]
    B --> C["Asimetrik Mondrian Conformal / ACI"]
    C -->|"{0} Emin: Meşru"| D["✅ Otomatik Onay (Auto-Approve)"]
    C -->|"{1} Emin: Fraud"| E["🚫 Otomatik Engelleme (Auto-Block)"]
    C -->|"{0,1} Belirsiz"| F["🧑‍💻 HITL Analist Kuyruğu"]
    F -->|"Kapasite İçi: Beklenen Kayıp (p × FN) Sırasıyla"| G["🪪 SHAP İlk 3 Etken Gerekçe Kartı"]
    F -->|"Kapasite Taşması"| H["⚖️ Bayes Maliyet-Optimize Eşik t*"]
```

---

## 📊 Doğrulanmış Benchmark Sonuçları (Gerçek Veri & Drift Senaryosu)

Proje yalnızca sentetik veriyle değil, **284.807 gerçek Avrupa kredi kartı işlemi** içeren dünyaca ünlü **ULB Credit Card Fraud** veri setiyle de uçtan uca test edilmiştir. Her iki veri seti de Streamlit arayüzünde tek tıkla seçilebilir.

### 1. Gerçek Veri: ULB European Credit Card Fraud (OpenML ID 1597)
- **Veri:** 284.807 gerçek kredi kartı işlemi (48 saat, 492 gerçek fraud — **%0.17 aşırı dengesiz sınıf oranı**).
- **Kronolojik Bölünme:** İlk %60 Train (`170.884`) → Sonraki %20 Calibration (`56.961`) → Son %20 Test (`56.962`, `75` gerçek fraud).
- **Model Performansı (Test):** `ROC-AUC = 0.9791` | `PR-AUC = 0.7941` | `ECE = 0.0003`.
- **İş Varsayımları:** Fraud Kaybı = `1.500 EUR`, Yanlış Engelleme = `120 EUR`, İnceleme = `15 EUR`, Kapasite = `40 vaka/saat`, Asimetrik Mondrian (`α₁ = 0.12`, `α₀ = 0.0003`).

| Strateji | Toplam Maliyet (EUR) | Kaçırılan Fraud (FN) | Yanlış Engelleme (FP) | İnceleme (HITL) | Fraud Yakalama |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Klasik Eşik (`0.50`) | `32.460` | `31.500` | `960` | `0` | `%72.0` |
| Maliyet Optimize Eşik (`t* = 0.07`) | `29.040` | `27.000` | `2.040` | `0` | `%76.0` |
| **Conformal HITL (Asimetrik Mondrian)** | **`28.120`** | **`17.130`** | `4.990` | `6.000` | **`%84.8`** |

> **Önemli Teknik Ders (Neden Asimetrik Mondrian?):** `%0.13` gibi aşırı dengesiz gerçek fraud verisinde simetrik `α₀ = α₁ = 0.08` kullanmak meşru müşterilerin ~%8'ini yanlışlıkla otomatik engellemeye iter. Asimetrik Mondrian kontrolü (`α₀ = 0.0003`, `α₁ = 0.12`) meşru sınıfta yanlış otomatik engellemeyi sınırda tutarken fraud yakalama oranını **%72.0'den %84.8'e** çıkarır ve hem Klasik (0.50) hem de Bayes Maliyet-Optimize eşikten daha düşük toplam maliyet üretir.

### 2. Concept Drift Senaryosu: 90 Günlük Fintek Fraud Replay (Sentetik)
- **Veri:** 12.000 zaman damgalı işlem (`7.200` Train / `2.400` Calibration / `2.400` Test). Test döneminin son diliminde dolandırıcı taktikleri değişir (**concept drift** — fraud oranı %11'den %19'a yükselir).
- **İş Varsayımları:** Fraud Kaybı = `4.500 TL`, Yanlış Engelleme = `350 TL`, İnceleme = `45 TL`, Kapasite = `45 vaka/gün`, `α = 0.10`.

| Strateji | Toplam Maliyet (TL) | Kaçırılan Fraud (FN) | Yanlış Engelleme (FP) | İnceleme (HITL) | Fraud Yakalama |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Klasik Eşik (`0.50`) | `1.960.350` | `1.953.000` | `7.350` | `0` | `%6.9` |
| Maliyet Optimize Eşik (`t* = 0.07`) | `1.011.450` | `823.500` | `187.950` | `0` | `%60.7` |
| **Conformal HITL (3 Bölgeli)** | **`676.345`** | **`573.930`** | **`64.435`** | `37.980` | **`%72.6`** |

---

## 🧰 Neyi Nerede Kullandık? (Mimari & Teknoloji Haritası)

| Bileşen / Kütüphane | Görevi | İlgili Dosya |
| :--- | :--- | :--- |
| **Gerçek Veri Yükleyici (`fetch_openml`)** | OpenML 1597 (ULB 284.807 işlem) veri setini indirip kronolojik saatlik pencerelere dönüştürür. | `src/risk_sim/data/real_loader.py` |
| **Sentetik Drift Üreteci & Temporal Splitter** | 90 günlük concept drift içeren fintek verisi üretir ve sızıntısız Train/Calib/Test bölünmesi yapar. | `src/risk_sim/data/loader.py` |
| **Model & Kalibrasyon (`lightgbm`, `scikit-learn`)** | LightGBM (veya `HistGradientBoostingClassifier` fallback) eğitimi; ROC-AUC, PR-AUC, Brier, ECE ölçümü. | `src/risk_sim/models/trainer.py` |
| **Split / Asimetrik Mondrian Conformal & ACI** | Sonlu örneklem kapsama garantili 3 bölgeli tahmin kümeleri (`{0}`, `{0,1}`, `{1}`) ve drift altında online `αₜ` adaptasyonu (Gibbs & Candès, 2021). | `src/risk_sim/models/conformal.py` |
| **SHAP Gerekçe Kartı (`shap.TreeExplainer`)** | HITL kuyruğuna düşen işlemler için riski en çok etkileyen ilk 3 etkeni Türkçe gerekçe kartına çevirir. | `src/risk_sim/models/explain.py` |
| **Finansal Maliyet Matrisi & Kapasite Router'ı** | Net TL/EUR maliyet hesabı, Bayes optimal eşik ve kapasite dolunca beklenen kayba göre önceliklendirme. | `src/risk_sim/decision/cost_matrix.py`, `router.py` |
| **Drift Replay Değerlendirici** | Zaman pencereli statik Split Conformal vs. ACI kapsama ve maliyet kıyaslaması. | `src/risk_sim/evaluation/drift_sim.py` |
| **İnteraktif Simülatör (`streamlit`, `plotly`)** | 2 veri seti + 4 iş maliyeti slider'ı + 3 sekme (Maliyet Simülatörü, SHAP Kuyruğu, Drift & ACI Takibi). | `app/streamlit_app.py` |
| **Sızıntı Kapısı (`ml-leakcheck`, `pytest`, CI)** | Zaman sızıntısı, müşteri çakışması, adversarial validation ve statik AST kod taraması. | `tests/test_leakage.py`, `.github/workflows/ci.yml` |

---

## 📁 Klasör Yapısı

```text
conformal-risk-sim/
├── .github/workflows/ci.yml           # pytest + ml-leakcheck veri & kod sızıntısı kapısı
├── data/
│   ├── real_creditcard/               # ULB gerçek veri (56.9k calib + 56.9k test + top-1500 SHAP)
│   └── sample/                        # 90 günlük concept drift senaryosu artefaktları
├── src/risk_sim/
│   ├── data/
│   │   ├── loader.py                  # Temporal splitter + sentetik drift veri üreteci
│   │   └── real_loader.py             # ULB Credit Card Fraud (OpenML 1597) yükleyici
│   ├── models/
│   │   ├── trainer.py                 # LightGBM / HistGBDT + kalibrasyon metrikleri
│   │   ├── conformal.py               # Split, Asimetrik Mondrian & Adaptive Conformal (ACI)
│   │   └── explain.py                 # SHAP üst 3 etken gerekçe kartı
│   ├── decision/
│   │   ├── cost_matrix.py             # Net maliyet hesaplayıcı & Bayes optimal eşik
│   │   └── router.py                  # 3 bölgeli yönlendirici + kapasite kısıtı
│   ├── evaluation/
│   │   └── drift_sim.py               # Zaman pencereli coverage & maliyet takibi
│   └── pipeline.py                    # Gerçek & sentetik veri artefakt derleyici
├── app/
│   └── streamlit_app.py               # 3 sekmeli interaktif Streamlit simülatörü
└── tests/
    ├── test_leakage.py                # ml-leakcheck entegrasyon testi
    ├── test_cost_matrix.py
    └── test_conformal_router.py
```

---

## 🚀 Hızlı Başlangıç

### 1. Kurulum

```bash
git clone https://github.com/mervebyrk/conformal-risk-sim.git
cd conformal-risk-sim
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Streamlit Simülatörünü Çalıştırma

```bash
streamlit run app/streamlit_app.py
```

Uygulama açıldığında sol menüden hem **Gerçek ULB Credit Card Fraud (284.807 işlem)** hem de **90 Günlük Concept Drift** veri setleri arasında anında geçiş yapabilirsiniz. Artefaktları sıfırdan yeniden üretmek için:

```bash
python -m risk_sim.pipeline all       # Her iki veri setini yeniden eğitir (OpenML'den indirir)
python -m risk_sim.pipeline real      # Sadece gerçek ULB Credit Card Fraud artefaktlarını üretir
python -m risk_sim.pipeline synthetic # Sadece sentetik drift artefaktlarını üretir
```

### 3. Testler ve `ml-leakcheck` Doğrulaması

```bash
pytest -v
ml-leakcheck scan-code src/risk_sim
```

---

## 📚 Veri Seti & Akademik Referanslar

- **ULB Credit Card Fraud Dataset (OpenML ID 1597):** Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, Gianluca Bontempi (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI, pp. 159–166.
- **Adaptive Conformal Inference (ACI):** Isaac Gibbs & Emmanuel Candès (2021). *Adaptive Conformal Inference Under Distribution Shift.* NeurIPS 2021.
- **Sızıntı Kapısı (Dogfooding):** [`ml-leakcheck`](https://github.com/mervebyrk/ml-leakcheck) — Tabular ve zaman serisi ML projeleri için otomatik veri ve kod sızıntısı denetleyicisi.

---

## 📄 Lisans

MIT — detaylar için [LICENSE](LICENSE) dosyasına bakabilirsiniz.
