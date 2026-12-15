import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from bolmeler import deney1, deney2, deney3, OZELLIK_SETLERI

OZ = OZELLIK_SETLERI["paket_pencere"]      # paket + zaman penceresi
sonuc = {}

for no, deney in [("1", deney1), ("2", deney2), ("3", deney3)]:
    egitim, test = deney()
    model = XGBClassifier(n_estimators=100, max_depth=6, n_jobs=-1,
                          random_state=42, eval_metric="logloss")
    model.fit(egitim[OZ], egitim["sinif"])

    ornek = test.sample(5000, random_state=42)[OZ]      # hız için 5000 test örneği
    degerler = shap.TreeExplainer(model).shap_values(ornek)

    onem = np.abs(degerler).mean(axis=0)                # ortalama |SHAP|
    sonuc["Deney " + no] = pd.Series(onem / onem.sum(), index=OZ)  # oran olarak

    shap.summary_plot(degerler, ornek, show=False)
    plt.savefig(f"shap_deney{no}.png", dpi=200, bbox_inches="tight")
    plt.close()

tablo = pd.DataFrame(sonuc).sort_values("Deney 1", ascending=False)
tablo.to_csv("shap_onem.csv")
print((tablo * 100).round(1).to_string())