import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, average_precision_score)
from xgboost import XGBClassifier


def modelleri_getir(tohum=42):
    """Üç model. MLP için ölçekleme pipeline'a bağlı: sadece eğitim verisine fit edilir."""
    return {
        "RF": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=tohum),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, n_jobs=-1,
                                 random_state=42, eval_metric="logloss"),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=50,
                          early_stopping=True, random_state=42)),
    }


def degerlendir(model, X_egitim, y_egitim, X_test, y_test):
    """Modeli eğit, testte metrikleri hesapla."""
    t0 = time.time()
    model.fit(X_egitim, y_egitim)
    tahmin = model.predict(X_test)
    olasilik = model.predict_proba(X_test)[:, 1]
    return {
        "dogruluk": accuracy_score(y_test, tahmin),
        "kesinlik": precision_score(y_test, tahmin, zero_division=0),
        "duyarlilik": recall_score(y_test, tahmin, zero_division=0),
        "f1": f1_score(y_test, tahmin, zero_division=0),
        "pr_auc": average_precision_score(y_test, olasilik),
        "sure_sn": time.time() - t0,
    }