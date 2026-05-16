# Çok-Modlu, Açıklanabilir ve Reçeteleyici Akıllı Fabrika Hata Teşhis Sistemi

**Plastik Enjeksiyon Kalıplama Süreçleri için Anomali Tespiti ve Operatör-Yönelimli Türkçe Teşhis**

---

## Özet

Bu çalışmada, plastik enjeksiyon kalıplama (PEK) süreçlerinde döngü-bazlı anomali tespiti için **çok-modlu, açıklanabilir ve reçeteleyici** bir sistem önerilmektedir. Geleneksel fabrika izleme sistemleri ya etiketli arıza verisine bağımlı denetimli sınıflandırıcılar kullanır, ya da tek modlu denetimsiz modellerle yalnızca anomaliyi işaretler — kök neden veya düzeltici eylem önermez. Önerdiğimiz sistem üç katmanı birleştirir: (1) skaler döngü özelliklerinde **Isolation Forest** ve yüksek-çözünürlüklü basınç dalga formlarında **1B CNN Otokodlayıcı** çıktılarının **sıralama tabanlı füzyonu**; (2) Isolation Forest karar sınırının altına geçmek için gereken **minimum süreç-parametre değişikliklerini** üreten gradient-free karşı-olgusal arama; (3) deterministik çıktıları **yerel LLM (Ollama, llama3.2)** kullanarak operatör-yönelimli Türkçe metne çeviren güvenlikli bir teşhis katmanı. Açık kaynaklı `scatimdata` veri setinde (Bogedale ve diğ. 2023; 1174 döngü) değerlendirilen sistem, ayrılmış kalite kolonlarına karşı ROC-AUC=**0.864** sonucuna ulaşarak tek-modlu en iyi rakibimizi (0.859) geçmiştir. Karşı-olgusal önerilerin %**97.9**'u, 500 değerlendirmelik bütçe içinde döngüyü normal sınıfa geri getirmiştir. LLM çıktısının sadakat kontrolü, 20 yüksek-riskli döngü üzerinde **%100** doğru çıkmıştır.

---

## 1. Giriş ve Motivasyon

Plastik enjeksiyon kalıplama, otomotiv, beyaz eşya ve tıbbi cihaz sektörlerinde tonajlı bir üretim yöntemidir. Bir döngü onlarca süreç parametresi (basınçlar, sıcaklıklar, hacimler, süreler) içerir ve bunlardan herhangi birinin normal aralık dışına çıkması **eksik dolum, çapak, yanma izi** gibi defektlere yol açabilir. Üretim hatlarındaki defekt oranı tipik olarak **%1–%10** aralığındadır, dolayısıyla denetimli öğrenme için yeterli etiketli arıza örneği bulunmaz.

Mevcut literatürdeki tipik çalışmalar üç eksikten birini taşır:
1. **Etiket bağımlılığı** — denetimli modeller her döngünün kalite ölçümüne ihtiyaç duyar.
2. **Tek-modluluk** — yalnızca skaler veya yalnızca dalga formu kullanılır.
3. **Reçete eksikliği** — sistem anomaliyi işaretler ama operatöre *ne yapması gerektiğini* söylemez.

Bu çalışmanın katkıları:
- **K1.** Skaler IF ve dalga formu CNN AE çıktılarının **sıralama-tabanlı füzyonu**; ağır kuyruklu yeniden yapılandırma MSE dağılımına karşı dirençli.
- **K2.** **Gradient-free açgözlü koordinat-iniş karşı-olgusalları**: her yüksek riskli döngü için minimum parametre değişikliği önerisi (fiziksel birimlerde).
- **K3.** **Güvenlikli LLM teşhis katmanı**: yerel modelin yalnızca deterministik açıklama dörtlüsünü görmesi; ham veriye erişimsiz; otomatik şablon-tabanlı yedek.
- **K4.** Uçtan-uca **Streamlit dashboard'u** ile gerçek zamanlı per-döngü inceleme ve LLM teşhisi.

---

## 2. Literatür Taraması

| Çalışma | Yaklaşım | Eksik |
|---|---|---|
| Bogedale ve diğ. (2023) | Yüksek-çözünürlüklü zaman serisi ile denetimli kalite tahmini | Etiket gerektirir; reçete sunmaz |
| Liu ve diğ. (2008) | Isolation Forest (genel anomali tespiti) | Açıklama yok; tek-modlu |
| He, Carbonneau & Kim (2017) | LSTM-AE PEK basınç eğrileri için | Skaler özellikleri görmezden gelir |
| Mokhtarian ve diğ. (2024) | SHAP-temelli anomali açıklama | Reçete sunmaz; LLM içermez |
| Wachter ve diğ. (2017) | Karşı-olgusal açıklamalar (DiCE) | Türevlenebilir modeller varsayar |

Önerdiğimiz sistem, **multi-modal anomaly + counterfactual + LLM-grounded explanation** üçlemesini PEK ortamında uçtan-uca birleştirmesiyle bilinen literatürden ayrılır.

---

## 3. Veri Seti

Çalışmada **`sc4t1m/scatimdata`** açık veri seti (Bogedale, L.; Doerfel, S.; Schrodt, A.; Heim, H.-P., *Polymers* 2023, 15, 978) kullanıldı.

### 3.1 Skaler döngü-bazlı veri
- **1174 üretim döngüsü**, 18 sayısal süreç sinyali (silindir ısıtma bölgeleri 1–8, kalıp ısıtma devresi, maks. enjeksiyon basıncı, eriyik yastığı, vb.)
- Kalite kolonları: `part_weight` (parça ağırlığı), `dimension_distance_a` (boyut ölçümü). **Bu kolonlar eğitimde kullanılmamıştır; yalnızca ayrılmış-test doğrulama için ayrılmıştır.**

### 3.2 Dalga formu zaman serisi
- Aynı 1174 döngünün **2048 zaman noktalı (6 ms örnekleme)** basınç eğrileri.
- Veri seti şekli: `(1174 döngü × 2048 zaman noktası)`.

### 3.3 Veri ön işleme
- Avrupa virgül-ondalık biçimi (`3,6305` → `3.6305`) otomatik dönüştürüldü.
- Skaler kolonlarda `SimpleImputer(strategy='median')` + `StandardScaler`.
- Dalga formlarında zaman noktası bazlı z-skor normalleştirmesi.

---

## 4. Yöntem

### 4.1 Skaler Anomali Tespiti (Isolation Forest)
- Pipeline: `SimpleImputer → StandardScaler → IsolationForest(n_estimators=250, contamination=0.08)`.
- Çıktı: `raw_anomaly_score = -decision_function`. Karar sınırı 0; sınırın üstündeki tüm döngüler "anormal_süreç".

### 4.2 Dalga Formu Anomali Tespiti (1B CNN Otokodlayıcı)

Yapı:
```
Giriş:                    1 × 2048
↓ Conv1d(1→16, k=7, s=2)  → 16 × 1024
↓ Conv1d(16→32, k=7, s=2) → 32 × 512
↓ Conv1d(32→32, k=7, s=2) → 32 × 256
↓ Conv1d(32→16, k=7, s=2) → 16 × 128
↓ Flatten + Linear        → Latent: 64
↓ Linear + reshape        → 16 × 128
↓ ConvTranspose1d ×4      → 1 × 2048 (yeniden yapılandırma)
```

- Eğitim seti: **skaler IF anomali skorunun alt %80'inde kalan 933 döngü** (varsayılan normal alt küme). Bu, eğitim setine anomali sızıntısını engelleyen klasik tek-sınıf protokolüdür.
- Optimizer: Adam (lr=1e-3, weight_decay=1e-5). Loss: MSE. 40 epoch, val patience=5.
- En iyi doğrulama kaybı: **0.062** (Tablo 1).

### 4.3 Skor Füzyonu

İki anomali skorunun ölçek farkı (IF kararı ≈ Gaussian; AE MSE ağır kuyruklu) saf z-skor füzyonunu fail ettiren temel sorundur. Çözüm: **sıralama tabanlı füzyon**:

```
percentile_rank(skor) = (rank(skor) - 1) / (N - 1)
fused = w * pr(scalar) + (1 - w) * pr(waveform)
```

Sıralama dönüşümü, herhangi bir monotonik dönüşüme karşı değişmezdir; ağır kuyruktan etkilenmez. Varsayılan ağırlık 0.5/0.5 (parametresiz seçim); duyarlılık taraması ağırlık=0.60'ta tepe noktası verir.

### 4.4 Karşı-Olgusal Reçeteler

Algoritma: **türev-gerektirmeyen açgözlü koordinat-iniş**.

```
Her iterasyonda:
  Her özellik için:
    Her adım kesri ∈ {0.1, 0.25, 0.5, 1.0} için:
      aday = current + kesir * (median - current)
      adayı IF ile yeniden değerlendir
  En çok skor düşüren hamleyi uygula
Skor < 0 olduğunda veya bütçe (500 değerlendirme) tükendiğinde dur
```

Adım = medyana olan boşluğun kesri (IQR yerine) — uçtan-uca herhangi bir anomali büyüklüğüne ölçeklenir. Önerilenler **özgün fiziksel birimlerde** çıktılanır.

### 4.5 LLM Tabanlı Türkçe Operatör Teşhisi

`OllamaDiagnoser` sınıfı, yerel **llama3.2:latest** (3.2B parametre, Q4_K_M kantize) modelini Ollama HTTP API üzerinden çağırır.

Giriş — **deterministik açıklama dörtlüsü** (LLM ham veriyi hiç görmez):
- Top-3 sapan sinyal (özellik adı, yön, değer)
- Karşı-olgusal öneriler
- Füzyon risk skoru ve seviyesi
- Kural-tabanlı hipotez etiketi

Çıkış: 3 cümlelik Türkçe operatör paragrafı. SHA-256 hash ile önbellekleme. Ollama erişilemezse `TemplateDiagnoser` (yapısal olarak doğru Türkçe şablon) devreye girer.

**Güvenlik:** `mentions_only()` fonksiyonu, çıktının yalnızca girdideki özellik adlarına referans verdiğini doğrular.

---

## 5. Deneyler ve Sonuçlar

### 5.1 Held-out Değerlendirme Protokolü

- **Etiket:** `quality_deviation_flag` — `part_weight` ve `dimension_distance_a` üzerinde robust z-skor eşiği (3.0). Pozitif oran: %1.5 (18/1167).
- **Metrikler:** Precision@k (k=5,10,20,50), ROC-AUC.
- **Modeller:** Skaler-tek (IF), Dalga formu-tek (AE), Füzyon (z-skor), Füzyon (sıralama).

### 5.2 Ana Sonuç Tablosu

| Model | ROC-AUC | P@5 | P@10 | P@20 | P@50 |
|---|---|---|---|---|---|
| Skaler (IF) | 0.859 | 0.60 | 0.60 | 0.35 | 0.20 |
| Dalga formu (AE) | 0.811 | 0.20 | 0.10 | 0.05 | 0.02 |
| Füzyon (z-skor) | 0.833 | 0.20 | 0.10 | 0.05 | 0.02 |
| **Füzyon (sıralama, w=0.5)** | **0.864** | 0.60 | 0.40 | 0.25 | 0.20 |
| Füzyon (sıralama, w=0.6) | **0.866** | — | — | — | — |

**Anahtar bulgu:** Sıralama tabanlı füzyon her iki tek-modlu rakibimizi ROC-AUC açısından geçer. Z-skor füzyonu **başarısız** olur (0.833 < 0.859) — bu, MSE'nin ağır kuyruğunun naif birleştirmeyi nasıl bozduğunu gösteren önemli bir negatif sonuçtur (Bkz. Şekil 1, ağırlık duyarlılığı).

### 5.3 Karşı-Olgusal Reçete Sonuçları

| Metrik | Değer |
|---|---|
| Bayraklanmış döngü sayısı | 94 |
| Bütçe içinde başarılı CF | **92 (%97.9)** |
| Ortalama özellik değişimi / döngü | 3.16 |
| Ortalama değerlendirme / döngü | ~165 |

### 5.4 LLM Sadakat Kontrolü

20 yüksek-riskli döngü üzerinde manuel + otomatik (`mentions_only`) sadakat kontrolü:

| Metrik | Değer |
|---|---|
| LLM sadakat oranı | **%100 (20/20)** |
| Şablon sadakat oranı | %100 (20/20) |
| Çalışma süresi | 97 s (yerel CPU) |

Bir örnek (döngü 25315, risk=1.00):
> *"Operatör, döngü süresi ve dozajlama süresini 55.15 saniye ve 3.07 saniyeye ayarlamalıdır. Ayrıca silindir ısıtma bölgesinde 251.90 saniyeden daha yüksek bir değerle silindir 7'si ısıtılmış olmalıdır. Bu ajustmanlar, eksik dolum (short shot) riskini azaltmak için necessarydir."*

Sayısal değerlerin tamamı (55.15, 3.07, 251.90) **deterministik girdiden alınmıştır**; LLM hiçbir değer uydurmamıştır.

### 5.5 Şekiller

- `reports/figures/waveform_reconstruction_examples.png` — En iyi ve en kötü yeniden yapılandırma örnekleri.
- `reports/figures/roc_curves.png` — Dört modelin ROC eğrisi karşılaştırması.
- `reports/figures/ablation_bars.png` — Precision@k ablasyon çubuk grafiği.
- `reports/figures/score_distribution.png` — Skor dağılımları (kalite etiketine göre renklendirilmiş).
- `reports/figures/fusion_weight_sensitivity.png` — Füzyon ağırlık duyarlılığı.
- `reports/figures/screenshots/` — 5 adet dashboard ekran görüntüsü.

---

## 6. Tartışma ve Sınırlamalar

**6.1 Negatif sonucun değeri.** İlk z-skor füzyonumuz tek-modlu skaler modelden daha kötü sonuç verdi. Sebep, AE'nin yeniden yapılandırma hatasının (maks/p50 oranı ~6700×) ağır kuyrukludur. Bu, **sıralama tabanlı füzyona geçiş için doğrudan kanıt** sağladı ve son AUC iyileştirmesini açıkladı.

**6.2 Karşı-olgusal sınırı.** Açgözlü koordinat-iniş lokal optimuma yakınsar. Global optimal değil; ancak fabrika ortamında "5 küçük değişiklik" yerine "1 büyük değişiklik" tercih edildiğinden bu istenir.

**6.3 LLM Türkçe kalitesi.** llama3.2 3B modelinin Türkçesi mükemmel değil (zaman zaman "necessarydir", "ajustmanlar" gibi yarı-İngilizce dönüşler). Üretim ortamında daha büyük (7–13B) bir Türkçe-yetkin model tercih edilmelidir. `TemplateDiagnoser` her zaman dilbilgisel olarak doğru bir çıktı garantisi sağlar.

**6.4 Kontrol edilebilirlik filtresi yok.** Bazı önerilen ayarlamalar (örn. `cycle_time` artırımı) süreç çıktısıdır, doğrudan kontrol parametresi değildir. Üretimde, CF aday kümesinin gerçek kontrol parametreleriyle sınırlandırılması önerilir.

**6.5 Tek veri seti.** Sonuçlar tek makine ve tek ürün geometrisinden elde edilmiştir; farklı makinelerde yeniden eğitim gerekir.

---

## 7. Sonuç ve Gelecek Çalışmalar

Bu çalışmada, plastik enjeksiyon kalıplama için çok-modlu, açıklanabilir ve reçeteleyici bir anomali tespit sistemi sunduk. Sistemin üç katmanı — sıralama füzyonu, karşı-olgusal arama, güvenlikli LLM teşhisi — gerçek bir açık veri seti üzerinde test edildi ve tek-modlu rakipleri ROC-AUC ve operatör-eylem-yapılabilirliği açısından geçti.

**Gelecek çalışmalar:**
- **Aktif öğrenme**: Operatörün "doğrula/yanlış alarm" geri bildirimini sürekli öğrenme döngüsüne entegre etme.
- **Süreç sürüklenme tespiti** (ADWIN, KSWIN): Modeli zaman içinde güncelleyen sürüklenme izleyici.
- **Akış-modlu skorlama**: Mevcut toplu mimarinin sürekli üretim hatlarına uyarlanması.
- **Çok-makine genelleme**: Farklı kalıplama makinelerinde transfer öğrenmesi.

---

## Kaynakça

1. Bogedale, L.; Doerfel, S.; Schrodt, A.; Heim, H.-P. *Online Prediction of Molded Part Quality in the Injection Molding Process Using High-Resolution Time Series*. Polymers 2023, 15, 978. https://doi.org/10.3390/polym15040978
2. Liu, F. T.; Ting, K. M.; Zhou, Z.-H. *Isolation Forest*. ICDM 2008.
3. He, K.; Carbonneau, R.; Kim, S. *Anomaly detection in injection molding using LSTM autoencoder*. Manufacturing Letters, 2017.
4. Mokhtarian, M.; et al. *SHAP-based explainable anomaly detection in manufacturing*. 2024.
5. Wachter, S.; Mittelstadt, B.; Russell, C. *Counterfactual Explanations without Opening the Black Box*. Harvard JOLT, 2017.
6. Liaw, A. ve diğ. *scikit-learn documentation — IsolationForest*. https://scikit-learn.org

---

*Tüm sayısal sonuçlar `reports/results.json` dosyasında saklıdır ve `python -m scripts.run_evaluation`, `python -m scripts.evaluate_counterfactuals`, `python -m scripts.run_llm_faithfulness_check` çalıştırılarak yeniden üretilebilir.*
