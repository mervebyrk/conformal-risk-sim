# 🛡️ conformal-risk-sim

[![CI](https://github.com/mervebyrk/conformal-risk-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/mervebyrk/conformal-risk-sim/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Leakage Gate: ml-leakcheck](https://img.shields.io/badge/leakage%20gate-ml--leakcheck-brightgreen.svg)](https://github.com/mervebyrk/ml-leakcheck)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AUC 0.95 tek başına yetmez:** Bankacılık / fintek fraud ve e-ticaret churn senaryolarında gerçek **finansal maliyet matrisini** ve **günlük analist inceleme kapasitesini** optimize eden; **Conformal Prediction** ile belirsiz vakaları otomatik olarak **İnsan İncelemesine (Human-in-the-Loop / HITL)** ayıran ve **SHAP Gerekçe Kartı** üreten uçtan uca karar simülatörü.

---

## 🎯 Neden `conformal-risk-sim`?

- **3 Bölgeli Karar Motoru (Split & Mondrian Conformal):**
  - `{0}` → **Otomatik Onay (Auto-Approve)**
  - `{0, 1}` → **İnsan İncelemesi (HITL Kuyruğu)** — günlük analist kapasitesi dolarsa beklenen kayba (`expected_loss = p * fraud_loss`) göre önceliklendirme
  - `{1}` → **Otomatik Engelleme (Auto-Block)**
- **Gerçek Finansal Maliyet Kıyaslaması:** Klasik eşik (`0.50`), Bayes maliyet-optimize eşik ($t^* = \frac{C_{FP}}{C_{FP}+C_{FN}}$) ve kapasite kısıtlı Conformal HITL stratejilerinin anlık TL bazlı maliyet kırılımı.
- **Concept Drift & Adaptif Conformal Inference (ACI):** Zamanla fraud örüntüleri değiştiğinde statik Split Conformal ile online ACI'nin kapsama (coverage) performansını karşılaştırır.
- **Analist İçin SHAP Gerekçe Kartı:** HITL kuyruğuna düşen her vaka için *"Neden belirsiz kuyruğuna düştü?"* sorusunu ilk 3 SHAP etkeniyle Türkçe olarak özetler.
- **Sıfır Sızıntı CI Kapısı (`ml-leakcheck` Dogfooding):** Zaman bazlı train / calibration / test bölünmesi ve kaynak kod, her push/PR'da [`ml-leakcheck`](https://github.com/mervebyrk/ml-leakcheck) ile otomatik doğrulanır.

---

## 🏗️ Mimari & Klasör Yapısı

```text
conformal-risk-sim/
├── .github/workflows/ci.yml       # pytest + ml-leakcheck veri & kod sızıntısı kapısı
├── data/sample/                   # Hızlı demo için önceden hesaplanmış parquet artefaktları
├── src/risk_sim/
│   ├── data/loader.py             # Zaman bazlı (temporal) fraud veri üreteci & splitter
│   ├── models/
│   │   ├── trainer.py             # LightGBM / HistGBDT eğitimi & ECE kalibrasyon metrikleri
│   │   ├── conformal.py           # Split Conformal (Marginal & Mondrian) + ACI
│   │   └── explain.py             # SHAP üst 3 etken çıkarıcı (gerekçe kartı)
│   ├── decision/
│   │   ├── cost_matrix.py         # Net TL maliyet matrisi & Bayes optimal eşik
│   │   └── router.py              # 3 bölgeli yönlendirici + günlük kapasite kısıtı
│   ├── evaluation/drift_sim.py    # Zaman pencereli coverage & drift replay simülasyonu
│   └── pipeline.py                # Demo artefakt derleyici
├── app/streamlit_app.py           # 3 sekmeli interaktif Streamlit simülatörü
└── tests/
    ├── test_leakage.py            # ml-leakcheck entegrasyon testi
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

### 2. Streamlit Simülatörünü Başlatma

```bash
streamlit run app/streamlit_app.py
```

Uygulama `data/sample/` içindeki hazır artefaktlarla milisaniyeler içinde açılır. Artefaktları sıfırdan yeniden üretmek için:

```bash
python -m risk_sim.pipeline
```

### 3. Testler ve `ml-leakcheck` Sızıntı Kapısı

```bash
pytest -v
ml-leakcheck scan-code src/risk_sim
```

---

## 📊 3 Sekmeli Simülatör Özellikleri

1. **Maliyet & Kapasite Simülatörü:** Ortalama fraud kaybı (TL), yanlış engelleme maliyeti (TL), manuel inceleme maliyeti (TL) ve günlük maksimum analist kapasitesi slider'larıyla anlık strateji kıyaslaması.
2. **Analist İnceleme Kuyruğu (SHAP):** Beklenen kayba göre sıralanmış `{0,1}` belirsiz vakaları ve seçilen vaka için 3 maddelik SHAP gerekçe kartı.
3. **Concept Drift & ACI Takibi:** Drift sonrası statik Split Conformal ile Adaptif Conformal Inference (ACI) kapsama oranlarının zaman serisi karşılaştırması.

---

## 📄 Lisans

MIT
