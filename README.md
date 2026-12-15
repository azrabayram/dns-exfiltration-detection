# DNS Veri Sızdırma Tespiti (CIC-Bell-DNS-EXF-2021)

DNS üzerinden veri sızdırma (exfiltration) trafiğini makine öğrenmesiyle tespit eden
ve sonuçların değerlendirme yöntemine ne kadar bağlı olduğunu inceleyen çalışma.
Modeller: Random Forest (RF), XGBoost, MLP. Açıklanabilirlik: SHAP.

## Klasör yapısı
```
dns-exfiltration-detection/
├── src/             # Python kodları (veri hazırlama, modeller, deneyler, analiz)
├── results/         # Çalıştırmayla üretilmiş sonuç tabloları (CSV) ve SHAP grafikleri
├── requirements.txt # Bağımlılıklar
└── README.md
```

## Veri
CIC-Bell-DNS-EXF-2021: https://www.unb.ca/cic/datasets/dns-exf-2021.html

Yalnızca `stateless_features-*.csv` dosyaları (18 adet) kullanılır; `veriseti/` klasörüne konur.
Veri depoda yoktur (boyut ve lisans nedeniyle). Etiketler dosya adından türetilir:
saldırı dosyaları (heavy/light) = 1, normal (benign) dosyalar = 0.

| Kaynak | Satır |
|---|---|
| heavy (saldırı) | 251.670 |
| light (saldırı) | 42.683 |
| normal (benign_genel, benign_heavy, light_benign) | 462.858 |

## Yöntem
1. **Ön işleme:** Dosyalar birleştirilir, zaman damgasına göre sıralanır. Metin içeren
   `longest_word` ve `sld` sütunları çıkarılır, 12 sayısal paket özelliği kalır.
2. **Zaman penceresi özellikleri:** Her kayıt kendi içinde, yalnızca geçmiş paketlere bakarak:
   son 1/5/30 saniyedeki paket sayısı (`hiz_*`) ve son 50 paketin ortalamaları (`ort_*_50`)
3. **Üç değerlendirme senaryosu:**
   - Deney 1: rastgele %70 / %30 bölme
   - Deney 2: yakalama dosyasına göre bölme (aynı dosya eğitim ve testte yer almaz)
   - Deney 3: yoğun saldırıdan hafif saldırıya aktarım (heavy + benign_heavy ile eğit, light + light_benign ile test)
4. **Ek analizler:** özellik grubu ablation'ı, 5 tohumla tekrar, karışık akış testi (Deney 4), SHAP.

MLP için ölçekleme (`StandardScaler`) yalnızca eğitim verisine fit edilir. (veri sızıntısını önlemek için pipeline içinde)

## Kurulum
```
pip install -r requirements.txt
```

## Çalıştırma sırası
Komutlar projenin ana klasöründen çalıştırılır (`veriseti/` klasörü burada olmalıdır).
Çıktılar (CSV, PNG) komutun çalıştırıldığı klasöre yazılır; `results/` klasörü bizim çalıştırmalarımızın çıktılarını içerir.
```
python src/birlestir.py                     # 18 CSV -> data.csv
python src/temizle.py                       # temiz.csv (12 paket + 6 pencere özelliği)
python src/bolmeler.py                      # bölme kontrolü (boyutlar, ortak dosya)
python src/calistir.py 1 paket_pencere      # Deney 1; 2 ve 3 için tekrarla
python src/calistir.py 1 paket              # karşılaştırma: sadece paket özellikleri
python src/sonuc_tablosu.py                 # sonuclar.csv
python src/shap_analiz.py                   # SHAP (shap_onem.csv, shap_deney*.png)
python src/ablation.py                      # özellik grubu ablation (ablation.csv)
python src/tohumlar.py                      # 5 tohum, ortalama ± std (tohum_sonuclari.csv)
python src/karisik.py                       # karışık akış testi
```

## Dosyalar (src/)
| Dosya | Görev |
|---|---|
| `birlestir.py` | CSV'leri okur, etiketler, birleştirir |
| `temizle.py` | Metin sütunlarını çıkarır, pencere özelliklerini üretir |
| `bolmeler.py` | Üç deneyin eğitim/test bölmeleri |
| `modeller.py` | RF, XGBoost, MLP ve metrikler |
| `calistir.py` | Bir deneyi üç modelle çalıştırır |
| `sonuc_tablosu.py` | Sonuçları tek tabloda toplar |
| `shap_analiz.py` | SHAP özellik önemleri |
| `ablation.py` | Özellik grubu ablation |
| `tohumlar.py` | 5 tohumla tekrar |
| `karisik.py` | Karışık akış testi |
| `inceleme.py` | Veri üzerinde ilk inceleme (satır sayıları, eksik değerler) |

## Bulgular (özet)
- Yalnızca paket özellikleriyle F1 yaklaşık 0,73-0,78 (doğruluk %74-77): sınıflar büyük ölçüde örtüşüyor.
  Normal satırların yaklaşık %40-45'i bir saldırı satırıyla birebir aynı özellik değerlerine sahip.
- Zaman penceresi eklenince F1 yaklaşık 0,98-0,999: Deney 1 ≈ 0,982, Deney 2 ≈ 0,982-0,984, Deney 3 ≈ 0,998-0,999.
  Üç model birbirine çok yakın; sonucu özellik seti belirliyor. 5 tohumda standart sapma ≤ 0,0004.
- Ablation: tek özellik (`hiz_30s`) bile F1 ≈ 0,98 veriyor. SHAP'ta `hiz_30s` en önemli özellik.

## Sınırlılıklar
- Saldırı ve normal trafik ayrı kayıtlarda yakalanmış, etiketler dosya düzeyinde, kaynak IP yok.
- Karışık akış testinde (saldırı ve normal trafik aynı akışta) ayrı kayıtlarla eğitilen modelin
  F1'i ≈ 0,003'e düşer, karışık akışla eğitilince ≈ 0,52 olur. Yüksek oranlar bu nedenle
  gerçek ağ trafiğine genellenemez; zaman penceresi özellikleri kayıt yapısını yansıtıyor olabilir.
- Karışık akış testi basitleştirilmiş bir simülasyondur. (iki kayıt aynı başlangıca hizalanır)