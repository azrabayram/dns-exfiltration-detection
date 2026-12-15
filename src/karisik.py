import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from bolmeler import deney3, OZ, OZ_PENCERE

OZELLIKLER = OZ + OZ_PENCERE
veri = pd.read_csv("temiz.csv", parse_dates=["timestamp"])


def pencere_hesapla(g):
    """Pencere özelliklerini, sınıfa bakmadan TÜM akış üzerinden hesapla."""
    g = g.sort_values("timestamp").set_index("timestamp")
    for w in ["1s", "5s", "30s"]:
        g["hiz_" + w] = g["entropy"].rolling(w).count()
    g["ort_entropy_50"] = g["entropy"].rolling(50, min_periods=1).mean()
    g["ort_len_50"] = g["len"].rolling(50, min_periods=1).mean()
    g["ort_labels_50"] = g["labels"].rolling(50, min_periods=1).mean()
    return g.reset_index()


def karisik_akis(saldiri_kaynak, normal_kaynak):
    """Saldırı ve normal kaydı aynı başlangıca hizalayıp tek akışta birleştir."""
    s = veri[veri.kaynak == saldiri_kaynak][["timestamp", "sinif", "dosya"] + OZ].copy()
    n = veri[veri.kaynak == normal_kaynak][["timestamp", "sinif", "dosya"] + OZ].copy()
    s0 = s["timestamp"].min()
    n["timestamp"] = n["timestamp"] - n["timestamp"].min() + s0   # aynı anda başlamış gibi
    son = min(s["timestamp"].max(), n["timestamp"].max())         # sadece örtüşen bölge
    akis = pd.concat([s[s.timestamp <= son], n[n.timestamp <= son]])
    return pencere_hesapla(akis)


def model_egit(d):
    m = XGBClassifier(n_estimators=100, max_depth=6, n_jobs=-1,
                      random_state=42, eval_metric="logloss")
    return m.fit(d[OZELLIKLER], d["sinif"])


def olc(ad, m, d):
    p = m.predict(d[OZELLIKLER])
    y = d["sinif"]
    print(f"{ad:42s} | doğruluk {accuracy_score(y, p):.4f} | kesinlik {precision_score(y, p, zero_division=0):.4f} "
          f"| duyarlılık {recall_score(y, p):.4f} | F1 {f1_score(y, p):.4f}")


# 1) Ayrı kayıtlarla eğit, ayrı kayıtlarla test et
egitim_saf, test_saf = deney3()
m_saf = model_egit(egitim_saf)
olc("Ayrı kayıt eğitim -> ayrı kayıt test", m_saf, test_saf)

# 2) Aynı modeli karışık akışta test et
test_karisik = karisik_akis("light", "light_benign")
olc("Ayrı kayıt eğitim -> karışık akış test", m_saf, test_karisik)

# 3) Karışık akışla eğit (heavy), karışık akışta test et (light)
egitim_karisik = karisik_akis("heavy", "benign_heavy")
m_karisik = model_egit(egitim_karisik)
olc("Karışık akış eğitim -> karışık akış test", m_karisik, test_karisik)
