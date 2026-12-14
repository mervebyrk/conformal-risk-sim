# conformal-risk-sim — Proje Şartnamesi (Spec)

## 1. Proje Özeti
**conformal-risk-sim**, fintek/bankacılık (fraud) veya e-ticaret (churn) senaryolarında sadece ROC-AUC/F1 skorunu değil, **gerçek iş maliyetini ve analist inceleme kapasitesini** optimize eden; **Conformal Prediction** ile belirsiz vakaları otomatik olarak **İnsan İncelemesine (Human-in-the-Loop / HITL)** ayıran uçtan uca bir karar simülasyon sistemidir.

## 2. Çözdüğü Problem
- Klasik ML projeleri `threshold = 0.5` veya F1 optimizasyonu ile biter; ancak gerçek iş dünyasında yanlış engellemenin (False Positive) müşteri kaybı maliyeti ile kaçırılan dolandırıcılığın (False Negative) finansal zararı çok farklıdır.
- Operasyon ekiplerinin günlük manuel inceleme kapasitesi sınırlıdır (ör. günde en fazla 500 vaka).
- Modelin "emin olmadığı" vakaları istatistiksel kapsama garantisiyle (*Conformal Prediction*) ayırıp analiste açıklamasıyla birlikte (SHAP gerekçe kartı) sunan şeffaf bir açık kaynak referans mimari eksikliği vardır.

## 3. Rakip Analizi & Konumlandırma
| Araç / Yaklaşım | Güçlü Yönü | Boşluk / Farkımız |
| :--- | :--- | :--- |
| **MAPIE (`scikit-learn-contrib`)** | Güçlü conformal algoritmaları | Saf algoritma kütüphanesi; finansal maliyet matrisi, analist kapasitesi ve karar arayüzü yok. |
| **Klasik Kaggle Fraud/Churn Repoları** | Hızlı model eğitimi | Zaman bazlı split, veri sızıntısı CI kontrolü ve iş maliyeti simülasyonu eksik. |
| **Ticari Risk Platformları (Feedzai, Stripe Radar vb.)** | Üretimde kanıtlanmış | Kapalı kaynak ve yüksek maliyetli; öğrenme ve kıyaslama için açık referans sunmuyor. |

## 4. MVP Kapsamı (v0.1.0)
1. **Sıfır Sızıntı Veri Hattı (Dogfooding):** Zaman bazlı train / calibration / test bölünmesi + CI/CD hattında **Proje 1 (`ml-leakcheck`)** ile otomatik sızıntı kapısı.
2. **3 Bölgeli Karar Motoru (Conformal HITL):**
   - `{0}` → **Otomatik Onay (Auto-Approve)**
   - `{0, 1}` → **İnsan İncelemesi (HITL Kuyruğu)**
   - `{1}` → **Otomatik Engelleme / Müdahale (Auto-Block)**
3. **Finansal Maliyet & Kapasite Simülatörü (Streamlit):**
   - 4 etkileşimli parametre: Ortalama fraud/churn kaybı (TL), yanlış engelleme maliyeti (TL), manuel inceleme maliyeti (TL), günlük maksimum analist kapasitesi.
   - Anlık karşılaştırma: **Klasik Eşik (0.5) vs. Maliyet Optimize Eşik vs. Conformal HITL** net finansal etki grafiği.
4. **Konsept Kayması (Concept Drift) & Adaptif Conformal (ACI) Sekmesi:** Zamanla dağılım kaydığında klasik conformal vs. adaptif conformal kapsama (coverage) oranının karşılaştırılması.
5. **Analist İçin SHAP Gerekçe Kartı:** HITL kuyruğuna düşen her işlem için *"Neden belirsiz kuyruğuna düştü?"* sorusunu 3 maddede açıklayan özet kart.

## 5. Başarı Kriterleri
- Herkesin kurulum yapmadan deneyebileceği canlı Streamlit uygulaması (hazır örnek veri seti ile).
- `ml-leakcheck` entegrasyonunun GitHub Actions'ta yeşil geçtiğinin belgelenmesi.
- İş birimlerinin ve teknik liderlerin doğrudan anlayabileceği net TL/maliyet tasarrufu çıktıları.
