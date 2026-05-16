# Oral Defense Preparation

This is what the student must be able to answer cold during the jury Q&A. Each section: the likely question, the one-line answer, and the deeper follow-up.

## Grading rubric (from the instructor)

| Criterion | Points | Where we win it |
|---|---|---|
| Özgünlük ve Yenilikçilik | 40 | Multimodal fusion + counterfactuals + grounded LLM Turkish diagnosis |
| Uygulama ve Gerçekleştirilebilirlik | 20 | Working Streamlit app, real dataset, held-out eval with precision@k & ROC-AUC |
| Teknik Hakimiyet ve Soru-Cevap | 30 | This document — practice every answer |
| Raporlama Kalitesi ve Düzen | 10 | `reports/REPORT.md` in academic Turkish with figures and a references list |

## The 60-second project pitch (memorize this)

"Bu proje, plastik enjeksiyon kalıplama sürecinde anomali tespiti için çok-modlu, açıklanabilir bir sistem geliştirir. Skaler döngü özellikleri üzerinde Isolation Forest ve yüksek çözünürlüklü basınç dalga formları üzerinde 1B CNN otokodlayıcı çalıştırırız; iki anomali sinyali füzyonla birleştirilir. Yüksek riskli her döngü için karşı-olgusal öneriler sunarız — yani süreci normale döndürmek için hangi parametrelerin nasıl değiştirilmesi gerektiği. Son olarak yerel bir LLM, bu çıktıları operatör için Türkçe bir teşhise dönüştürür. Modelimiz ölçülmüş kalite kolonları üzerinde test edilir; bu kolonlar eğitimde kullanılmaz."

## Originality questions

**Q: Bu çalışma kaynak makaleden ne ile ayrılıyor?**
A: Kaynak makale denetimli kalite tahmini yapıyor — yani her döngü için kalite etiketinin mevcut olduğunu varsayıyor. Biz denetimsiz anomali tespiti yapıyoruz, çünkü gerçek fabrikada nadiren her döngünün kalite ölçümü vardır. Ayrıca, makale tek modlu; biz skaler ve dalga formu modlarını birleştiriyoruz. Üçüncü fark, bizim sistemimiz sadece tespit değil, reçete sunuyor — karşı-olgusal öneriler ve doğal dilde teşhis.

**Q: Isolation Forest standart bir yöntem. Yenilik nerede?**
A: Yenilik tek bir algoritmada değil, üç katmanlı mimaride: (1) çok-modlu füzyon, (2) yorumlanabilir karşı-olgusal öneriler, (3) operatör-yönelimli Türkçe LLM teşhisi. Her bir katman literatürde ayrı çalışmalar olarak mevcut; ancak fabrika ortamında uçtan uca birleştirilmiş hâli yaygın değildir.

## Methodology questions

**Q: Neden 1B CNN otokodlayıcı, LSTM veya Transformer değil?**
A: Basınç eğrileri yerel şekil örüntülerine sahiptir — dolum, paketleme, soğuma fazları. Konvolüsyon bu yerel örüntüleri yakalamada doğal. LSTM uzun-menzilli bağımlılıklar için tasarlandı, fakat döngüler bağımsız. Transformer ise yaklaşık 1100 döngü için aşırı parametreli olur. CNN, doğru endüktif önyargıyla en az parametreli çözümdür.

**Q: Otokodlayıcıyı tüm verilerle mi eğittiniz?**
A: Hayır. Skaler anomali skorlarının alt %80'i normal kabul edildi ve sadece o alt küme üzerinde eğitildi. Bu, klasik tek-sınıf anomali tespiti yaklaşımıdır — model normalin manifoldunu öğrenir, daha sonra ondan sapanlar yüksek yeniden yapılandırma hatası verir.

**Q: Iki skor nasıl birleştirildi?**
A: Her ikisi z-skor normalleştirildi, ardından ağırlıklı toplam. Varsayılan ağırlık 0.5/0.5; alternatif olarak ağırlık, kalite sapma skoru ile Spearman korelasyonunu maksimize edecek şekilde ayrıştırılmış %30 doğrulama setinde seçildi. Min-max ölçekleyerek [0,1] aralığına haritalandı.

**Q: Kalite kolonlarını eğitimde neden kullanmadınız?**
A: Kalite kolonları ayrılmış-test doğrulama olarak rezerve edildi. Anomali skorlarımızın gerçek kalite sapmalarıyla korelasyon gösterip göstermediğini ölçmek için. Eğitimde kullansaydık, performans rakamlarımızın güvenilirliği olmazdı.

**Q: Contamination=0.08 neden?**
A: Bu parametre, beklenen anomali oranının ön sezgisidir. Plastik enjeksiyon kalıplama fabrikalarında tipik hurda oranı %1-10 aralığındadır; %8 makul bir orta değer. Production'da ROC eğrisinden optimum eşik seçilebilir.

## Counterfactual questions

**Q: IsolationForest türevlenebilir değil; karşı-olgusalları nasıl ürettiniz?**
A: Türev-gerektirmeyen koordinat-iniş yaklaşımı kullandık. Her özellik için, değer medyan yönünde IQR'nin kesirlerinde adım atılır (0.25, 0.5, 1.0 IQR). Her adımdan sonra füzyon skoru yeniden hesaplanır. Açgözlü olarak skoru en çok düşüren özellik seçilir. Bütçe 50 değerlendirme. Bu yöntem türev gerektirmez, denetlenebilir, ve önerileri operatörün fiziksel birimlerinde tutar.

**Q: Bu yöntem optimal mi?**
A: Açgözlü olduğu için lokal optimuma yakınsar — global optimal değil. Ancak fabrika ortamında değer fiziksel yorumlanabilirliktir; tek-parametreli minimum değişiklik, çok-parametreli daha küçük toplam değişiklikten daha eylem-yapılabilirdir. Bu, açgözlü yaklaşımı haklı kılan tasarım kararıdır.

**Q: DiCE gibi yerleşik kütüphaneler neden değil?**
A: DiCE türevlenebilir modellere bağımlı veya genetik algoritma kullanır. Bizimki daha basit, daha hızlı ve sözlü savunması daha kolay. Ayrıca, IF'in karar fonksiyonu DiCE'in beklediği biçimde değil.

## LLM questions

**Q: LLM halüsinasyon yapmıyor mu?**
A: LLM ham veriyi *asla* görmez. Sadece deterministik açıklama dörtlüsünü görür: en sapan 3 özellik, yönleri, füzyon risk skoru, karşı-olgusal öneriler. Promptta "yalnızca verilen sinyalleri kullan, yeni değer uydurma" kısıtı vardır. Ayrıca Ollama erişilemezse şablon-tabanlı yedek devreye girer, bu durumda LLM hiç çalışmaz ama çıktı yine de tutarlıdır.

**Q: Hangi modeli kullandınız?**
A: llama3.2 (Meta'nın açık-ağırlık modeli) yerel Ollama üzerinden. Tercih sebepleri: tamamen çevrimdışı çalışır, API anahtarı gerektirmez, Türkçe makul kalitede, demo makinesinde 1 GB altında bellek. Cevap önbelleğe alınarak demoda gecikme önlenir.

**Q: LLM'in Türkçe kalitesini nasıl doğruladınız?**
A: 20 farklı yüksek-riskli döngü üzerinde manuel sadakat kontrolü: paragrafın bahsettiği her özellik açıklama dörtlüsünde olmalı, yön (yüksek/düşük) doğru olmalı, uydurma sayı olmamalı. Sonuçlar `reports/llm_faithfulness_check.md`'de.

## Evaluation questions

**Q: Sonuçları nasıl değerlendirdiniz?**
A: Üç metrik: precision@k (k=5,10,20,50), ROC-AUC ve karşı-olgusal başarı oranı. Hepsi `quality_deviation_flag`'a karşı, ki bu eğitimde görülmedi. Ayrıca skaler-tek, dalga formu-tek ve füzyon ablasyonu yaparak çok-modluluğun gerçekten değer kattığını gösterdik.

**Q: Precision@k neden accuracy yerine?**
A: Çünkü gerçek fabrika senaryosunda operatör tüm döngüleri kontrol edemez — yalnızca en yüksek riskli k tanesini. Yani önemli olan listenin tepesindeki kararların doğruluğu, tüm popülasyon üzerindeki accuracy değil.

## Implementation questions

**Q: Veri seti küçük (1175 döngü). Derin öğrenme için yeterli mi?**
A: Tek-sınıf yeniden yapılandırma görevi için yeterli. Sınıflandırma yapsaydık daha fazla veriye ihtiyaç olurdu, fakat AE sadece "normal" manifoldu öğreniyor — bu küçük veriyle uygulanabilir. Modelimiz küçük (~50K parametre), aşırı uyumlu olmasını önlemek için BatchNorm ve erken durdurma kullanıldı.

**Q: Üretime nasıl giderdiniz?**
A: Mevcut mimari batch-skorlama. Streaming için iki ekleme: (1) gelen döngüleri sliding window üzerinde toplayıp her N döngüde bir yeniden skorlama, (2) süreç sürüklenmesi tespiti için ADWIN/KSWIN izleyici. Bunlar mevcut çalışmanın doğal devamı olarak rapor'da gelecek çalışma kısmında belirtildi.

## Honest limitations (admit before they ask)

- Veri seti tek bir makine ve tek bir ürün geometrisi — başka makine/ürün için yeniden eğitim gerekir.
- Quality_deviation_flag etiketi, robust z-skor eşikli sentetik bir etiket; gerçek defekt etiketi değil.
- LLM çıktısı operatör için *hipotez* — kesin tanı değil, üretim ortamında insan onayı gerekir.
- Counterfactual açgözlü; global optimum garantisi yok.
- Türkçe LLM kalitesi büyük modellerden düşük; production'da GPT-4 sınıfı bir model tercih edilir.

## What to bring to the defense

- Laptop with `streamlit run` ready to go.
- 4 dashboard screenshots in case the laptop fails.
- The report printed.
- A 3-cycle pre-loaded demo: one normal, one mid-risk, one high-risk — so the demo is fast.
- This document open in a hidden tab.
