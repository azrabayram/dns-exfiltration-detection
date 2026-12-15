import glob
import pandas as pd

# calistir.py'nin ürettiği tüm sonuç dosyalarını birleştir.
parcalar = [pd.read_csv(f) for f in sorted(glob.glob("sonuc_deney*_*.csv"))]
tum = pd.concat(parcalar, ignore_index=True)

tum = tum[["deney", "ozellik_seti", "model", "dogruluk", "kesinlik",
           "duyarlilik", "f1", "pr_auc"]].sort_values(["deney", "ozellik_seti", "model"])
tum.to_csv("sonuclar.csv", index=False)

print(tum.round(4).to_string(index=False))