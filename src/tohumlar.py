import pandas as pd
from bolmeler import deney1, deney2, deney3, OZELLIK_SETLERI
from modeller import modelleri_getir, degerlendir

OZ = OZELLIK_SETLERI["paket_pencere"]
kayit = []

for tohum in [1, 2, 3, 4, 5]:
    # Deney 1'de bölme de tohuma göre değişir; Deney 2 ve 3 sabit bölmedir.
    for no, deney in [("1", lambda: deney1(tohum)), ("2", deney2), ("3", deney3)]:
        egitim, test = deney()
        for ad, model in modelleri_getir(tohum).items():
            s = degerlendir(model, egitim[OZ], egitim["sinif"], test[OZ], test["sinif"])
            kayit.append({"deney": no, "model": ad, "tohum": tohum,
                          "dogruluk": s["dogruluk"], "f1": s["f1"]})
            print(f"tohum {tohum} | Deney {no} | {ad:8s} | doğruluk {s['dogruluk']:.4f} | F1 {s['f1']:.4f}")

tum = pd.DataFrame(kayit)
tum.to_csv("tohum_sonuclari.csv", index=False)

ozet = tum.groupby(["deney", "model"])[["dogruluk", "f1"]].agg(["mean", "std"])
print("\nOrtalama ± standart sapma (5 tohum):")
for (deney, model), satir in ozet.iterrows():
    print(f"Deney {deney} | {model:8s} | doğruluk {satir[('dogruluk','mean')]:.4f} ± {satir[('dogruluk','std')]:.4f}"
          f" | F1 {satir[('f1','mean')]:.4f} ± {satir[('f1','std')]:.4f}")