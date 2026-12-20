"""
Exoplanet Detection with AI - Kepler KOI Cumulative Dataset
Algoritmalar: Naive Bayes, SVM, KNN, Random Forest, Decision Tree
Çalıştırma:  python exoplanet_ml.py   (proje kök klasöründen)
Gerekli:     pip install pandas numpy scikit-learn matplotlib seaborn
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

RANDOM_STATE = 42
CSV_PATH = "data/cumulative.csv"
# koi_fpflag_* sütunları "false positive" etiketini neredeyse doğrudan verir.
# False -> daha dürüst/zor problem, True -> çok yüksek skor (sızıntı riski)
USE_FPFLAGS = False

# ------------------------------------------------------------------ 1) VERİ
df = pd.read_csv(CSV_PATH)
print("Ham veri:", df.shape)
print(df["koi_disposition"].value_counts(), "\n")

# CANDIDATE henüz doğrulanmamış -> çıkarıp ikili sınıflandırma yapıyoruz
df = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
y = (df["koi_disposition"] == "CONFIRMED").astype(int)   # 1 = gezegen, 0 = yanlış alarm

# ------------------------------------------------------- 2) ÖN İŞLEME
drop_cols = ["rowid", "kepid", "kepoi_name", "kepler_name", "koi_disposition",
             "koi_pdisposition",   # etiketin ön tahmini -> veri sızıntısı
             "koi_score",          # etiketle doğrudan ilişkili skor -> veri sızıntısı
             "koi_tce_delivname"]  # metinsel, işe yaramaz
if not USE_FPFLAGS:
    drop_cols += [c for c in df.columns if c.startswith("koi_fpflag")]

X = df.drop(columns=drop_cols)
X = X.dropna(axis=1, how="all")                          # tamamen boş sütunlar (koi_teq_err1/2)
X = X.select_dtypes(include=[np.number])
print("Özellik sayısı:", X.shape[1], "| Örnek sayısı:", X.shape[0])
print("Sınıf dağılımı:", y.value_counts().to_dict(), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# ---------------------------------------------------------- 3) MODELLER
def make_pipe(model, scale=True):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)

models = {
    "Naive Bayes":   make_pipe(GaussianNB()),
    "SVM":           make_pipe(SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE)),
    "KNN":           make_pipe(KNeighborsClassifier(n_neighbors=5)),
    "Random Forest": make_pipe(RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1), scale=False),
    "Decision Tree": make_pipe(DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE), scale=False),
}

# ------------------------------------------------- 4) EĞİTİM + DEĞERLENDİRME
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results, cms = [], {}
for name, pipe in models.items():
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    results.append({
        "Model": name,
        "CV Accuracy": cv_acc,
        "Test Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    })
    cms[name] = confusion_matrix(y_test, pred)
    print(f"===== {name} =====")
    print(classification_report(y_test, pred, target_names=["False Positive", "Confirmed"]))

res = pd.DataFrame(results).set_index("Model").round(4).sort_values("F1", ascending=False)
print("\n=== KARŞILAŞTIRMA TABLOSU ===")
print(res.to_string())
res.to_csv("results/model_sonuclari.csv")

# ------------------------------------------------------- 5) GRAFİKLER
ax = res[["Test Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].plot(
    kind="bar", figsize=(10, 5), ylim=(0, 1.05), rot=0)
ax.set_title("Model Performance Comparison"); ax.set_xlabel("Model"); ax.set_ylabel("Score"); plt.tight_layout()
plt.savefig("figures/model_karsilastirma.png", dpi=200); plt.close()

fig, axes = plt.subplots(1, 5, figsize=(22, 4))
for ax, (name, cm) in zip(axes, cms.items()):
    ConfusionMatrixDisplay(cm, display_labels=["False Positive", "Confirmed"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)
plt.tight_layout(); plt.savefig("figures/confusion_matrices.png", dpi=200); plt.close()

rf = models["Random Forest"].named_steps["model"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
plt.figure(figsize=(8, 6)); sns.barplot(x=imp.values, y=imp.index, color="steelblue")
plt.title("Random Forest - Top 15 Features"); plt.xlabel("Feature importance"); plt.ylabel("Feature"); plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=200); plt.close()
print("\nKaydedildi: results/model_sonuclari.csv, figures/*.png")
