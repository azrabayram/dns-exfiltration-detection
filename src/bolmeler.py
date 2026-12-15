import pandas as pd
from sklearn.model_selection import train_test_split

OZ = ["FQDN_count", "subdomain_length", "upper", "lower", "numeric",
      "entropy", "special", "labels", "labels_max", "labels_average",
      "len", "subdomain"]

# zaman penceresi özellikleri (temizle.py üretir)
OZ_PENCERE = ["hiz_1s", "hiz_5s", "hiz_30s",
              "ort_entropy_50", "ort_len_50", "ort_labels_50"]

# iki özellik seti: sadece paket özellikleri / paket + pencere
OZELLIK_SETLERI = {"paket": OZ, "paket_pencere": OZ + OZ_PENCERE}

veri = pd.read_csv("temiz.csv", parse_dates=["timestamp"])


def deney1(tohum=42):
    """Rastgele %70 eğitim / %30 test."""
    return train_test_split(veri, test_size=0.30, random_state=tohum,
                            stratify=veri["sinif"])


def deney2():
    """Yakalama dosyasına göre bölme: dosya türleri ve normal dosyalar ayrı."""
    tur = veri["dosya"].str.split("_").str[-1]
    saldiri = veri["sinif"] == 1
    egitim = (saldiri & tur.isin(["audio", "compressed", "exe", "image"])) | \
             veri["dosya"].isin(["benign_1", "benign_heavy_1", "benign_heavy_2"])
    test = (saldiri & tur.isin(["text", "video"])) | \
           veri["dosya"].isin(["benign_2", "benign_heavy_3", "light_benign"])
    return veri[egitim], veri[test]


def deney3():
    """Yoğun -> hafif: normal(benign_heavy)+heavy ile eğit, light_benign+light ile test."""
    egitim = veri["kaynak"].isin(["benign_heavy", "heavy"])
    test = veri["kaynak"].isin(["light_benign", "light"])
    return veri[egitim], veri[test]


def kesisim(egitim, test):
    """Test satırlarının kaçının özellik vektörü eğitimde de var? (0-1 arası)"""
    h = lambda d: pd.util.hash_pandas_object(d[OZ], index=False)
    return h(test).isin(set(h(egitim))).mean()


if __name__ == "__main__":
    for ad, f in [("Deney 1", deney1), ("Deney 2", deney2), ("Deney 3", deney3)]:
        e, t = f()
        print(f"\n{ad}")
        print(f"  eğitim: {len(e):>7}  (normal {int((e.sinif==0).sum())}, saldırı {int((e.sinif==1).sum())})")
        print(f"  test  : {len(t):>7}  (normal {int((t.sinif==0).sum())}, saldırı {int((t.sinif==1).sum())})")
        print(f"  ortak dosya: {sorted(set(e.dosya) & set(t.dosya))}")
        print(f"  test satırlarının eğitimde de bulunma oranı: %{100*kesisim(e, t):.1f}")