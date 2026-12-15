import pandas as pd
from pathlib import Path

# 18 dosyayı oku, her birine etiket ekle, birleştir.
parcalar = []
for yol in sorted(Path("veriseti").glob("stateless_features-*.csv")):
    ad = yol.name.replace("stateless_features-", "").replace(".pcap.csv", "")
    df = pd.read_csv(yol)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    df = df.sort_values("timestamp")

    # dosya adından etiketleri çıkar.
    if ad.startswith("heavy_"):
        kaynak, sinif = "heavy", 1
    elif ad == "light_benign":
        kaynak, sinif = "light_benign", 0
    elif ad.startswith("light_"):
        kaynak, sinif = "light", 1
    elif ad.startswith("benign_heavy"):
        kaynak, sinif = "benign_heavy", 0
    else:
        kaynak, sinif = "benign_genel", 0

    df["sinif"] = sinif        # 0 = normal, 1 = saldırı
    df["kaynak"] = kaynak
    df["dosya"] = ad
    parcalar.append(df)

veri = pd.concat(parcalar, ignore_index=True)
veri.to_csv("data.csv", index=False)

print("Toplam satır:", len(veri))
print(veri["kaynak"].value_counts())