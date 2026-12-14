# conformal-risk-sim — Mimari ve Klasör Yapısı

## 1. Önerilen GitHub Repo Yapısı
```text
conformal-risk-sim/
├── .github/
│   └── workflows/
│       └── ci.yml                 # pytest + ml-leakcheck veri sızıntısı kapısı
├── data/
│   └── sample/                    # Demo modu için hafif örnek veri/artefakt
├── src/
│   └── risk_sim/
│       ├── __init__.py
│       ├── data/
│       │   └── loader.py          # Zaman bazlı train/calib/test split
│       ├── models/
│       │   ├── trainer.py         # CatBoost / LightGBM + kalibrasyon
│       │   ├── conformal.py       # Split Conformal & Adaptive Conformal (ACI)
│       │   └── explain.py         # SHAP üst 3 etken çıkarıcı (gerekçe kartı)
│       ├── decision/
│       │   ├── cost_matrix.py     # Net kâr/zarar hesaplayıcı
│       │   └── router.py          # 3 bölgeli yönlendirici + kapasite kısıtı
│       └── evaluation/
│           └── drift_sim.py       # Zaman pencereli coverage & maliyet takibi
├── app/
│   └── streamlit_app.py           # İnteraktif Maliyet & Conformal HITL Simülatörü
├── tests/
│   ├── test_leakage.py            # ml-leakcheck entegrasyon testi
│   ├── test_cost_matrix.py
│   └── test_conformal_router.py
├── pyproject.toml
└── README.md
```

## 2. Veri ve Karar Akışı
1. **Eğitim & Kalibrasyon (Temporal Split):**
   - `Train`: Geçmiş dönem (ör. ilk %60 zaman dilimi)
   - `Calibration`: Orta dönem (sonraki %20) — Conformal eşikleri burada hesaplanır
   - `Test / Replay`: En güncel dönem (son %20) — Günlük akış ve drift simülasyonu burada çalışır
2. **Karar Yönlendirme:**
   - Model olasılıkları üretir → Conformal katmanı `alpha` (hata toleransı) değerine göre tahmin kümesi (`{0}`, `{0,1}`, `{1}`) çıkarır.
   - `{0,1}` kümesi analist kapasitesini aşarsa, belirsizlik/beklenen kayıp (`expected_loss = p * fraud_cost`) sırasına göre en kritik vakalar önceliklendirilir.
3. **Açıklanabilirlik:**
   - Seçilen belirsiz vaka için SHAP değerleri hesaplanıp Türkçe/İngilizce okunabilir 3 maddeye dönüştürülür.

## 3. Veri Seti Seçenekleri
- **Fraud:** IEEE-CIS Fraud Detection (zaman sütunu `TransactionDT` içerir, temporal split ve drift simülasyonu için ideal) veya sentetik/açık bankacılık fraud verisi.
- **Churn:** Telco / e-ticaret zaman damgalı abonelik verisi.
- *Not:* Canlı demo hızı için önceden eğitilmiş hafif model + test tahmin artefaktları (`parquet`) repoda saklanır; simülatör milisaniyeler içinde çalışır.
