import sys
import pandas as pd
from bolmeler import deney1, deney2, deney3, OZELLIK_SETLERI
from modeller import modelleri_getir, degerlendir

DENEYLER = {"1": deney1, "2": deney2, "3": deney3}

no = sys.argv[1]          # deney numarası: 1, 2 veya 3
set_adi = sys.argv[2]     # özellik seti: paket veya paket_pencere
OZ = OZELLIK_SETLERI[set_adi]
egitim, test = DENEYLER[no]()

sonuclar = []
for ad, model in modelleri_getir().items():
    s = degerlendir(model, egitim[OZ], egitim["sinif"], test[OZ], test["sinif"])
    s["model"], s["deney"], s["ozellik_seti"] = ad, no, set_adi
    print(f"Deney {no} | {set_adi:13s} | {ad:8s} | doğruluk {s['dogruluk']:.4f} | kesinlik {s['kesinlik']:.4f} | "
          f"duyarlılık {s['duyarlilik']:.4f} | F1 {s['f1']:.4f} | PR-AUC {s['pr_auc']:.4f} | {s['sure_sn']:.0f} sn")
    sonuclar.append(s)

pd.DataFrame(sonuclar).to_csv(f"sonuc_deney{no}_{set_adi}.csv", index=False)