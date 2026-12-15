import pandas as pd

veri = pd.read_csv("data.csv")

ozellikler = ["FQDN_count", "subdomain_length", "upper", "lower", "numeric",
              "entropy", "special", "labels", "labels_max", "labels_average",
              "longest_word", "sld", "len", "subdomain"]

# 1) Eksik değer
print("Eksik değerler:")
print(veri[ozellikler].isna().sum()[lambda s: s > 0])

# 2) Tekrar eden satırlar: kaç farklı özellik kombinasyonu var?
for s, ad in [(0, "normal"), (1, "saldırı")]:
    alt = veri[veri["sinif"] == s]
    print(f"\n{ad}: toplam {len(alt)}, farklı özellik satırı {len(alt.drop_duplicates(ozellikler))}")

# 3) İki metin sütunu: normalde ve saldırıda neye benziyor?
for sutun in ["longest_word", "sld"]:
    print(f"\n{sutun} örnekleri:")
    for s in [0, 1]:
        print(" sinif", s, veri[veri["sinif"] == s][sutun].astype(str).sample(6, random_state=1).tolist())