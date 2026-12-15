import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score
from bolmeler import deney1, deney2, deney3, OZ, OZ_PENCERE

HIZ = ["hiz_1s", "hiz_5s", "hiz_30s"]
ORT = ["ort_entropy_50", "ort_len_50", "ort_labels_50"]

# hangi özellik grubu sonucu taşıyor?
SETLER = {
    "sadece paket (12)": OZ,
    "sadece hiz_* (3)": HIZ,
    "sadece ort_*_50 (3)": ORT,
    "sadece hiz_30s (1)": ["hiz_30s"],
    "paket + hiz_* (15)": OZ + HIZ,
    "paket + ort_*_50 (15)": OZ + ORT,
    "hepsi (18)": OZ + OZ_PENCERE,
}

kayit = []
for no, deney in [("1", deney1), ("2", deney2), ("3", deney3)]:
    egitim, test = deney()
    for ad, cols in SETLER.items():
        m = XGBClassifier(n_estimators=100, max_depth=6, n_jobs=-1,
                          random_state=42, eval_metric="logloss")
        m.fit(egitim[cols], egitim["sinif"])
        p = m.predict(test[cols])
        kayit.append({"set": ad, "deney": "Deney " + no,
                      "dogruluk": accuracy_score(test["sinif"], p),
                      "f1": f1_score(test["sinif"], p)})

sonuc = pd.DataFrame(kayit)
sonuc.to_csv("ablation.csv", index=False)
tablo = sonuc.pivot(index="set", columns="deney", values="f1").reindex(list(SETLER))
print("F1:")
print(tablo.round(4).to_string())