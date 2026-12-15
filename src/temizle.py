import pandas as pd

veri = pd.read_csv("data.csv", parse_dates=["timestamp"])

# iki metin sütununu çıkar.
veri = veri.drop(columns=["longest_word", "sld"])

# Zaman penceresi özellikleri: her dosya (yakalama) kendi içinde,
# sadece GEÇMİŞ paketlere bakarak hesaplanır.
parcalar = []
for dosya, g in veri.groupby("dosya"):
    g = g.sort_values("timestamp").set_index("timestamp")
    for pencere in ["1s", "5s", "30s"]:
        g["hiz_" + pencere] = g["entropy"].rolling(pencere).count()   # son 1/5/30 sn'deki paket sayısı
    g["ort_entropy_50"] = g["entropy"].rolling(50, min_periods=1).mean()  # son 50 paketin ortalaması
    g["ort_len_50"] = g["len"].rolling(50, min_periods=1).mean()
    g["ort_labels_50"] = g["labels"].rolling(50, min_periods=1).mean()
    parcalar.append(g.reset_index())

veri = pd.concat(parcalar, ignore_index=True)
veri.to_csv("temiz.csv", index=False)
print("Satır sayısı:", len(veri))
print("Eksik değer:", veri.isna().sum().sum())
print("Sütunlar:", list(veri.columns))