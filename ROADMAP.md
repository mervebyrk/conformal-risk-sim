# conformal-risk-sim — Geliştirme Yol Haritası & Yayın Planı

## Hafta 1: Veri Pipeline, Model & `ml-leakcheck` Entegrasyonu
- [ ] Veri seti seçimi (IEEE-CIS alt kümesi veya zaman damgalı fraud/churn verisi) ve temporal split.
- [ ] `tests/test_leakage.py` içinde `ml-leakcheck` entegrasyonu ve GitHub Actions CI kurulumu.
- [ ] Baseline CatBoost/LightGBM eğitimi ve kalibrasyon değerlendirmesi.

## Hafta 2: Conformal Motor, Maliyet Optimizasyonu & Drift
- [ ] `conformal.py`: Split Conformal + Adaptive Conformal Inference (ACI) implementasyonu.
- [ ] `cost_matrix.py` ve `router.py`: 3 bölgeli karar motoru + analist kapasite kısıtı.
- [ ] `explain.py`: HITL vakaları için SHAP gerekçe kartı üreteci.

## Hafta 3: Streamlit Simülatör & Canlı Yayın
- [ ] 3 sekmeli Streamlit arayüzü:
  1. *Maliyet & Kapasite Simülatörü* (4 slider + anlık kâr/zarar kıyas grafiği)
  2. *Analist İnceleme Kuyruğu* (belirsiz vakalar + SHAP gerekçe kartı)
  3. *Concept Drift & Coverage Takibi* (zaman içinde kapsama grafiği)
- [ ] Streamlit Community Cloud veya Hugging Face Spaces canlı yayını.

## LinkedIn & GitHub Yayın Kurgusu
- **Hikâye Açısı:** *"AUC 0.95 tek başına yetmez: Bankacılık ve e-ticaret fraud/churn sistemlerinde modelin emin olmadığı vakaları Conformal Prediction ile insan incelemesine ayırıp analist kapasitesine göre net maliyeti optimize eden canlı simülatör."*
- **Görsel Kanca:** 20 saniyelik ekran kaydı (slider'ları oynattıkça net zararın nasıl düştüğünü ve HITL kuyruğunun SHAP gerekçe kartıyla güncellendiğini gösteren video).
- **Yorum Sorusu:** *"Üretimdeki risk/fraud modellerinizde karar eşiğini sadece F1/AUC'ye göre mi, yoksa finansal maliyet matrisi ve ekip kapasitesine göre mi belirliyorsunuz?"*
