# LLM Faithfulness Check

Audited 20 highest-risk flagged cycles. Faithfulness means the response references only features supplied in the explanation tuple.

| Metric | Value |
|---|---|
| LLM model | `llama3.2:latest` via Ollama |
| LLM faithfulness rate | **100%** (20/20) |
| Template faithfulness rate | **100%** (20/20) |
| Audit runtime | 96.8 s |

## Per-cycle results

### Cycle 25315 — LLM PASS
- risk=1.000, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, döngü süresi ve dozajlama süresini 55.15 saniye ve 3.07 saniyeye ayarlamalıdır. Ayrıca silindir ısıtma bölgesinde 251.90 saniyeden daha yüksek bir değerle silindir 7'si ısıtılmış olmalıdır. Bu ajustmanlar, eksik dolum (short shot) riskini azaltmak için necessarydir.

**Template:** Döngü 25315 için süreç risk skoru 1.00 (high) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: döngü süresi düşük (0.00), dozajlama süresi düşük (0.00), silindir ısıtma bölgesi 7 düşük (251.90). Önerilen ayarlama: döngü süresi değerini 0.00 yerine 55.15 olacak şekilde artırın; dozajlama süresi değerini 0.00 yerine 3.07 olacak şekilde artırın; enjeksiyon süresi değerini 0.00 yerine 0.93 olacak şekilde artırın.

### Cycle 25742 — LLM PASS
- risk=0.947, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, döngü süresi ve dozajlama süresi için daha uzun süreler kullanmalısınız. Bu, eksik dolum riskini azaltmak için necessarydir. Eriyik yastığı de 5.89 seviyesine çıkarılmalıdır.

**Template:** Döngü 25742 için süreç risk skoru 0.95 (high) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: döngü süresi düşük (0.00), dozajlama süresi düşük (0.00), enjeksiyon süresi düşük (0.00). Önerilen ayarlama: döngü süresi değerini 0.00 yerine 55.15 olacak şekilde artırın; eriyik yastığı değerini 0.74 yerine 5.89 olacak şekilde artırın.

### Cycle 25804 — LLM PASS
- risk=0.944, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, döngü süresi ve dozajlama süresi için daha uzun süreler kullanmalısınız. Eriyik yastığı de 5.89 seviyesine çıkarılmalıdır. Bu ayarlamalar, eksik dolum riskini azaltacaktır.

**Template:** Döngü 25804 için süreç risk skoru 0.94 (high) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: döngü süresi düşük (0.00), dozajlama süresi düşük (0.00), enjeksiyon süresi düşük (0.00). Önerilen ayarlama: eriyik yastığı değerini 0.13 yerine 5.89 olacak şekilde artırın; döngü süresi değerini 0.00 yerine 55.15 olacak şekilde artırın.

### Cycle 25262 — LLM PASS
- risk=0.938, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, özellikle dozajlama süresi ve silindir ısıtma bölgesinde yüksek değerlere dikkat etmelidir. Bu değerler, eksik dolum riski için endişe vericidir ve daha düşük değerlere çekilmelidir. Operatör, önerilen ayarlamaları uygulayarak risk skoruunu azaltabilir.

**Template:** Döngü 25262 için süreç risk skoru 0.94 (high) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: dozajlama süresi yüksek (15.49), silindir ısıtma bölgesi 8 yüksek (284.00), silindir ısıtma bölgesi 7 yüksek (278.10). Önerilen ayarlama: dozajlama süresi değerini 15.49 yerine 3.07 olacak şekilde azaltın; döngü süresi değerini 41.75 yerine 55.15 olacak şekilde artırın; geçiş hacmi değerini 9.97 yerine 9.98 olacak şekilde artırın.

### Cycle 25399 — LLM PASS
- risk=0.900, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri göz önünde bulundurerek, daha yüksek dolum ve daha iyi kalite üretebilmeli. Operatör, önerilen ayarlamaları uygulamaya geçmeli ve bu değişiklikler ile üretim hattının performance'ünü iyileştirmelidir.

**Template:** Döngü 25399 için süreç risk skoru 0.90 (high) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (246.50), silindir ısıtma bölgesi 7 düşük (242.10), silindir ısıtma bölgesi 6 düşük (244.00). Önerilen ayarlama: silindir ısıtma bölgesi 1 değerini 215.20 yerine 239.60 olacak şekilde artırın; silindir ısıtma bölgesi 5 değerini 240.30 yerine 260.00 olacak şekilde artırın; silindir ısıtma bölgesi 8 değerini 246.50 yerine 269.90 olacak şekilde artırın.

### Cycle 25681 — LLM PASS
- risk=0.894, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, döngü süresi ve enjeksiyon süresi için daha uzun süreler kullanmalısınız. Bu, eksik dolum riskini azaltmak ve kalıplamayı daha verimli hale getirmek için önemlidir. Lütfen bu ayarlamaları uygulayarak operasyonun verimliliğini artırmaya çalışın.

**Template:** Döngü 25681 için süreç risk skoru 0.89 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: döngü süresi düşük (0.00), dozajlama süresi düşük (0.00), enjeksiyon süresi düşük (0.00). Önerilen ayarlama: döngü süresi değerini 0.00 yerine 55.15 olacak şekilde artırın; enjeksiyon süresi değerini 0.00 yerine 0.93 olacak şekilde artırın.

### Cycle 25475 — LLM PASS
- risk=0.885, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, döngü süresini 55.15 saniye ve enjeksiyon süresini 0.93 saniye olarak ayarlamalıdır, çünkü bu değerler düşük beingi gösteriyor ve bu durum eksik dolum riski ile ilgili. Bu ayarlamalar, operatörün daha verimli bir şekilde plastik enjeksiyon kalıplama yapmasını sağlayacaktır.

**Template:** Döngü 25475 için süreç risk skoru 0.89 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: döngü süresi düşük (0.00), dozajlama süresi düşük (0.00), silindir ısıtma bölgesi 8 düşük (261.10). Önerilen ayarlama: döngü süresi değerini 0.00 yerine 55.15 olacak şekilde artırın; enjeksiyon süresi değerini 0.00 yerine 0.93 olacak şekilde artırın.

### Cycle 25403 — LLM PASS
- risk=0.884, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri görürse, bu durum eksik dolum (short shot) riski ile ilgili olabilir. Operatör, önerilen ayarlamaları uygulayarak, bu riski minimuma indirmeye çalışmalıdır. Bu adjustmentlar, operatöre daha yüksek kalite ve precisionli plastik enjeksiyon kalıplaması sağlama fırsatı sunar.

**Template:** Döngü 25403 için süreç risk skoru 0.88 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (244.30), silindir ısıtma bölgesi 7 düşük (239.90), silindir ısıtma bölgesi 6 düşük (240.40). Önerilen ayarlama: silindir ısıtma bölgesi 5 değerini 236.90 yerine 260.00 olacak şekilde artırın; silindir ısıtma bölgesi 4 değerini 237.30 yerine 259.90 olacak şekilde artırın; silindir ısıtma bölgesi 2 değerini 225.20 yerine 249.80 olacak şekilde artırın.

### Cycle 25865 — LLM PASS
- risk=0.880, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, döngü süresi ve dozajlama süresi için daha uzun süreler kullanmalısınız. Eksi dolum riski nedeniyle enjeksiyon süresi de daha uzun olmalıdır. Bu ayarlamalar, operatörün daha güvenli bir şekilde çalışmasını sağlayacaktır.

**Template:** Döngü 25865 için süreç risk skoru 0.88 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: döngü süresi düşük (0.00), dozajlama süresi düşük (0.00), enjeksiyon süresi düşük (0.00). Önerilen ayarlama: döngü süresi değerini 0.00 yerine 55.15 olacak şekilde artırın; eriyik yastığı değerini 2.50 yerine 5.89 olacak şekilde artırın.

### Cycle 25400 — LLM PASS
- risk=0.874, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri göründüğü için, bu bölgelerde dolum değerlerini kontrol edebilir ve gerekli ayarlamaları yapabilir. Operatör, bu ayarlamaları yaparken, daha yüksek dolum değerleri için silindir ısıtma bölgesi 4 ve 5'ini 259.90 ve 260.00'a, respectively olarak ayarlayabilir.

**Template:** Döngü 25400 için süreç risk skoru 0.87 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (245.70), silindir ısıtma bölgesi 7 düşük (241.40), silindir ısıtma bölgesi 6 düşük (243.00). Önerilen ayarlama: silindir ısıtma bölgesi 4 değerini 239.50 yerine 259.90 olacak şekilde artırın; silindir ısıtma bölgesi 3 değerini 233.30 yerine 250.00 olacak şekilde artırın; silindir ısıtma bölgesi 5 değerini 239.50 yerine 260.00 olacak şekilde artırın.

### Cycle 25401 — LLM PASS
- risk=0.873, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri gördüğünde, daha yüksek dolum ve ısı seviyeleri için ayarlamaları yapmalidir. Eksik dolum (short shot) riski nedeniyle önerilen ayarlamalar, daha stabil ve verimli bir üretim süreci sunar. Operatör, bu ayarlamaları uygulayarak, kaliteyi artırmaya ve üretim hatalarını azaltmaya çalışmalıdır.

**Template:** Döngü 25401 için süreç risk skoru 0.87 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (245.20), silindir ısıtma bölgesi 7 düşük (240.80), silindir ısıtma bölgesi 6 düşük (242.00). Önerilen ayarlama: silindir ısıtma bölgesi 5 değerini 238.60 yerine 260.00 olacak şekilde artırın; silindir ısıtma bölgesi 1 değerini 215.50 yerine 239.60 olacak şekilde artırın; silindir ısıtma bölgesi 7 değerini 240.80 yerine 265.00 olacak şekilde artırın.

### Cycle 25402 — LLM PASS
- risk=0.871, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri göründüğü için, bu bölgelerde dolum değerlerini kontrol edebilir ve gerekli ayarlamaları yapabilir. Operatör, bu ayarlamalar ile risk skoru 0.87'in altına indirmeye çalışabilir.

**Template:** Döngü 25402 için süreç risk skoru 0.87 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (244.70), silindir ısıtma bölgesi 7 düşük (240.30), silindir ısıtma bölgesi 6 düşük (241.20). Önerilen ayarlama: silindir ısıtma bölgesi 3 değerini 231.90 yerine 250.00 olacak şekilde artırın; silindir ısıtma bölgesi 4 değerini 238.10 yerine 259.90 olacak şekilde artırın; silindir ısıtma bölgesi 5 değerini 237.70 yerine 260.00 olacak şekilde artırın.

### Cycle 25926 — LLM PASS
- risk=0.864, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, döngü süresi ve dozajlama süresini 55.15 saniye olarak ayarlamalıdır. Eriyik yastığı de 5.89'a kadar ayarlanmalıdır. Bu ayarlamalar, eksik dolum (short shot) riskini azaltmak için necessarydir.

**Template:** Döngü 25926 için süreç risk skoru 0.86 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: döngü süresi düşük (0.00), dozajlama süresi düşük (0.00), enjeksiyon süresi düşük (0.00). Önerilen ayarlama: döngü süresi değerini 0.00 yerine 55.15 olacak şekilde artırın; eriyik yastığı değerini 3.18 yerine 5.89 olacak şekilde artırın.

### Cycle 25405 — LLM PASS
- risk=0.861, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri görürse, bu durumun causesını ve corresponding ayarlamaları yapmalıdır. Operatör, recommended adjustment valuesine uymak suretiyle, shot riskini azaltabilir ve daha iyi sonuçlar elde edebilir.

**Template:** Döngü 25405 için süreç risk skoru 0.86 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (243.70), silindir ısıtma bölgesi 7 düşük (239.30), silindir ısıtma bölgesi 6 düşük (239.40). Önerilen ayarlama: geçiş enjeksiyon basıncı değerini 814.17 yerine 643.53 olacak şekilde azaltın; silindir ısıtma bölgesi 7 değerini 239.30 yerine 265.00 olacak şekilde artırın; silindir ısıtma bölgesi 4 değerini 235.90 yerine 259.90 olacak şekilde artırın.

### Cycle 25404 — LLM PASS
- risk=0.858, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri görürse, bu durum eksik dolum (short shot) riski ile ilgili olabilir. Operatör, önerilen ayarlamalarla birlikte, silindir ısıtma bölgesinin optimal değerlerine ulaşmaya çalışmalıdır. Bu, daha yüksek kalite ve daha doğru plastik enjeksiyon kalıplaması için önemlidir.

**Template:** Döngü 25404 için süreç risk skoru 0.86 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (244.00), silindir ısıtma bölgesi 7 düşük (239.50), silindir ısıtma bölgesi 6 düşük (239.90). Önerilen ayarlama: silindir ısıtma bölgesi 5 değerini 236.20 yerine 260.00 olacak şekilde artırın; silindir ısıtma bölgesi 7 değerini 239.50 yerine 265.00 olacak şekilde artırın; silindir ısıtma bölgesi 8 değerini 244.00 yerine 269.90 olacak şekilde artırın.

### Cycle 25242 — LLM PASS
- risk=0.858, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde yüksek sinyalleri göz önünde bulundurerek, daha dengeli ve optimal bir dolum uygulaması yapmalidir. Eksik dolum (short shot) riski nedeniyle önerilen ayarlamalar, operatörün bu konudaki attentionini arttırmaya yardımcı olacaktır. Bu ayarlamaları uygulayarak, operatör, kaliteyi artırmak ve üretim verimliliğini artırabilir.

**Template:** Döngü 25242 için süreç risk skoru 0.86 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 6 yüksek (278.80), silindir ısıtma bölgesi 5 yüksek (273.60), silindir ısıtma bölgesi 3 yüksek (263.30). Önerilen ayarlama: silindir ısıtma bölgesi 5 değerini 273.60 yerine 260.00 olacak şekilde azaltın; silindir ısıtma bölgesi 6 değerini 278.80 yerine 265.00 olacak şekilde azaltın; silindir ısıtma bölgesi 1 değerini 252.30 yerine 239.60 olacak şekilde azaltın.

### Cycle 25398 — LLM PASS
- risk=0.854, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri gördüğünde, daha yüksek dolum ve ısı seviyeleri için ayarlamaları yapmalidir. Eksik dolum (short shot) riski nedeniyle suggested adjustmentlar ile silindir ısıtma bölgesinde daha yüksek ısı seviyeleri uygulamalıdır. Bu ajustmanlar, operatörün kalıptan daha iyi sonuçlar elde etmesine yardımcı olacaktır.

**Template:** Döngü 25398 için süreç risk skoru 0.85 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (247.50), silindir ısıtma bölgesi 7 düşük (243.00), silindir ısıtma bölgesi 6 düşük (245.10). Önerilen ayarlama: silindir ısıtma bölgesi 1 değerini 215.40 yerine 239.60 olacak şekilde artırın; silindir ısıtma bölgesi 7 değerini 243.00 yerine 265.00 olacak şekilde artırın; silindir ısıtma bölgesi 2 değerini 228.70 yerine 249.80 olacak şekilde artırın.

### Cycle 25406 — LLM PASS
- risk=0.844, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri ve corresponding değerleri göz önünde bulundurerek, bu değerleri 235.10 ile 260.00 arasında ve 235.40 ile 259.90 arasında değiştirmelidir. Bu ayarlamalar, eksik dolum (short shot) riskini azaltmak için necessarydir. Operatör, bu ayarlamaları yaparken, silindir ısıtma bölgesinde düşük sinyalleri göz önünde bulundurmalıdır.

**Template:** Döngü 25406 için süreç risk skoru 0.84 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (243.60), silindir ısıtma bölgesi 6 düşük (239.10), silindir ısıtma bölgesi 7 düşük (239.10). Önerilen ayarlama: silindir ısıtma bölgesi 5 değerini 235.10 yerine 260.00 olacak şekilde artırın; silindir ısıtma bölgesi 4 değerini 235.40 yerine 259.90 olacak şekilde artırın; silindir ısıtma bölgesi 2 değerini 224.70 yerine 249.80 olacak şekilde artırın.

### Cycle 25241 — LLM PASS
- risk=0.844, hypothesis=`burn_mark_or_material_degradation_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde yüksek sinyalleri ve potansiyel bir yanma izi riski olduğunu fark etti. Bu nedenle, recommended adjustmentlar uygulanarak, silindir ısıtma bölgesi 5 ve 6'ların değerleri azaltılmaya devam edecek ve operatör, bu değişikliklerin daha güvenli bir şekilde çalışmasını sağlayacaktır.

**Template:** Döngü 25241 için süreç risk skoru 0.84 (medium) seviyesinde; olası kök neden: yanma izi veya malzeme bozunma riski. En sapan sinyaller: silindir ısıtma bölgesi 6 yüksek (278.40), silindir ısıtma bölgesi 5 yüksek (273.30), silindir ısıtma bölgesi 3 yüksek (262.90). Önerilen ayarlama: silindir ısıtma bölgesi 5 değerini 273.30 yerine 260.00 olacak şekilde azaltın; silindir ısıtma bölgesi 4 değerini 272.30 yerine 259.90 olacak şekilde azaltın; silindir ısıtma bölgesi 6 değerini 278.40 yerine 265.00 olacak şekilde azaltın.

### Cycle 25397 — LLM PASS
- risk=0.838, hypothesis=`short_shot_or_underfill_risk`

**LLM:** Operatör, silindir ısıtma bölgesinde düşük sinyalleri göz önünde bulundurerek, daha yüksek dolum ve daha iyi kalite plastik üretebilmelidir. Operatör, önerilen ayarlamaları uygulayarak, risk skoru ve quality score'leri verbessirmeli ve üretim hatalarini minimuma indirmeli. Bu ajustmanlar ile operatör, daha efficient ve verimli bir üretim procesi oluşturabilir.

**Template:** Döngü 25397 için süreç risk skoru 0.84 (medium) seviyesinde; olası kök neden: eksik dolum (short shot) riski. En sapan sinyaller: silindir ısıtma bölgesi 8 düşük (248.60), silindir ısıtma bölgesi 7 düşük (244.10), silindir ısıtma bölgesi 6 düşük (246.20). Önerilen ayarlama: silindir ısıtma bölgesi 1 değerini 215.70 yerine 239.60 olacak şekilde artırın; silindir ısıtma bölgesi 7 değerini 244.10 yerine 265.00 olacak şekilde artırın; silindir ısıtma bölgesi 2 değerini 229.70 yerine 249.80 olacak şekilde artırın.
