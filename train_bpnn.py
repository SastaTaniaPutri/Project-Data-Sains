import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

os.makedirs("model", exist_ok=True)
os.makedirs("hasil_pengujian", exist_ok=True)
sns.set_theme(style="whitegrid")

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# ==========================================================
# 1. DATA UNDERSTANDING (BAB IV.1)
# ==========================================================
df = pd.read_csv("data/Crop_recommendation.csv")
print("=== 1. DATA UNDERSTANDING ===")
print("Ukuran awal dataset :", df.shape)
print("Jumlah kelas target :", df["label"].nunique())
print("\nStatistik Deskriptif:")
print(df[FEATURES].describe().round(2))

# Grafik 1: Distribusi 22 Kelas Tanaman
plt.figure(figsize=(10, 4.8))
counts = df["label"].value_counts().sort_index()
sns.barplot(x=counts.index, y=counts.values, color="#15803d")
plt.title("Distribusi Jumlah Sampel per Jenis Tanaman (22 Kelas)", fontweight="bold")
plt.xlabel("Jenis Tanaman")
plt.ylabel("Jumlah Data")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("hasil_pengujian/01_distribusi_kelas.png", dpi=150)
plt.close()

# Grafik 2: Heatmap Korelasi Antar 7 Fitur
plt.figure(figsize=(8, 6))
corr = df[FEATURES].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGn", square=True, linewidths=0.5)
plt.title("Heatmap Korelasi Antar Fitur Input", fontweight="bold")
plt.tight_layout()
plt.savefig("hasil_pengujian/02_heatmap_korelasi.png", dpi=150)
plt.close()

# ==========================================================
# 2. DATA PREPROCESSING — 7 TAHAP LENGKAP (BAB IV.2)
# ==========================================================
print("\n=== 2. DATA PREPROCESSING ===")

# 2.1 Data Cleaning (rapikan kolom, label, tipe numerik, & validasi batas fisik)
df.columns = [c.strip() for c in df.columns]
df["label"] = df["label"].astype(str).str.strip().str.lower()
for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

valid_mask = (
    (df["N"] >= 0) & (df["P"] >= 0) & (df["K"] >= 0) &
    (df["rainfall"] >= 0) &
    (df["humidity"].between(0, 100)) &
    (df["ph"].between(0, 14))
)
invalid_count = int((~valid_mask).sum())
df = df[valid_mask].copy()
print(f"[2.1 Data Cleaning] Baris tidak valid dihapus : {invalid_count}")

# 2.2 Penanganan Missing Value (cek + imputasi median)
missing_before = int(df.isnull().sum().sum())
for col in FEATURES:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())
df = df.dropna(subset=["label"])
missing_after = int(df.isnull().sum().sum())
print(f"[2.2 Missing Value] Sebelum: {missing_before} | Sesudah imputasi: {missing_after}")

# 2.3 Penanganan Data Duplikat
dup_before = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print(f"[2.3 Data Duplikat] Dihapus: {dup_before} | Sisa baris: {len(df)}")

# 2.4 Deteksi & Penanganan Outlier (Boxplot + IQR Capping per Kelas)
plt.figure(figsize=(10, 4.8))
sns.boxplot(data=df[FEATURES], palette="YlGn")
plt.title("Deteksi Outlier pada 7 Fitur Input (Metode Boxplot / IQR)", fontweight="bold")
plt.ylabel("Nilai Asli")
plt.tight_layout()
plt.savefig("hasil_pengujian/03_boxplot_outlier.png", dpi=150)
plt.close()

print("[2.4 Deteksi Outlier (IQR Global)]:")
for col in FEATURES:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
    print(f"   - {col:11s}: {n_out} data di luar batas IQR global")

capped_total = 0
for col in FEATURES:
    for crop in df["label"].unique():
        mask = df["label"] == crop
        q1 = df.loc[mask, col].quantile(0.25)
        q3 = df.loc[mask, col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out_mask = mask & ((df[col] < lower) | (df[col] > upper))
        capped_total += int(out_mask.sum())
        df.loc[mask, col] = df.loc[mask, col].clip(lower=lower, upper=upper)
print(f"   Total nilai ekstrem ditangani (IQR capping per kelas): {capped_total}")

# 2.5 Encoding Data Kategorikal (Target 'label' -> 0 s.d. 21)
X = df[FEATURES].values
le = LabelEncoder()
y = le.fit_transform(df["label"].values)
print(f"[2.5 Encoding] {len(le.classes_)} kelas di-encode: 0..{len(le.classes_)-1}")

# 2.6 Pembagian Data Training & Testing (80% Train : 20% Test, Stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"[2.6 Split Data] Training: {len(X_train)} baris (80%) | Testing: {len(X_test)} baris (20%)")

# 2.7 Standardisasi / Normalisasi (StandardScaler / Z-Score)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
print("[2.7 Standardisasi] Contoh sebelum scaling:", np.round(X_train[0], 2))
print("                    Sesudah StandardScaler :", np.round(X_train_s[0], 2))

df.to_csv("hasil_pengujian/Crop_recommendation_clean.csv", index=False)

# ==========================================================
# 3. EKSPERIMEN 3 KONFIGURASI BPNN (BAB IV.3 & IV.4)
# ==========================================================
configs = [
    {"name": "Model 1", "hidden": (16,), "lr": 0.01, "epochs": 100, "batch": 32},
    {"name": "Model 2", "hidden": (32, 16), "lr": 0.01, "epochs": 150, "batch": 32},
    {"name": "Model 3", "hidden": (64, 32, 16), "lr": 0.005, "epochs": 200, "batch": 32},
]

results = []
best_model, best_acc, best_cfg, best_pred = None, -1.0, None, None

plt.figure(figsize=(8, 4.8))
for cfg in configs:
    model = MLPClassifier(
        hidden_layer_sizes=cfg["hidden"],
        activation="relu",
        solver="adam",
        learning_rate_init=cfg["lr"],
        max_iter=cfg["epochs"],
        batch_size=cfg["batch"],
        random_state=42,
    )
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    row = {
        "name": cfg["name"],
        "hidden": "-".join(map(str, cfg["hidden"])),
        "hidden_layers": len(cfg["hidden"]),
        "lr": cfg["lr"],
        "epochs": cfg["epochs"],
        "batch": cfg["batch"],
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
    }
    results.append(row)
    plt.plot(model.loss_curve_, label=f"{cfg['name']} ({row['hidden']})", linewidth=2)

    if acc > best_acc:
        best_acc, best_model, best_cfg, best_pred = acc, model, row, y_pred

# Grafik 4: Kurva Training Loss
plt.title("Kurva Penurunan Loss Training 3 Eksperimen BPNN", fontweight="bold")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("hasil_pengujian/04_kurva_loss.png", dpi=150)
plt.close()

# Simpan Tabel Perbandingan 3 Model
res_df = pd.DataFrame(results)
print("\n=== 3. HASIL 3 EKSPERIMEN BPNN ===")
print(res_df.to_string(index=False))
res_df.to_csv("hasil_pengujian/hasil_eksperimen.csv", index=False)

# Grafik 5: Perbandingan Akurasi & F1-Score
plt.figure(figsize=(7.5, 4.5))
x = np.arange(len(results))
width = 0.35
b1 = plt.bar(x - width / 2, [r["accuracy"] for r in results], width, label="Accuracy (%)", color="#14532d")
b2 = plt.bar(x + width / 2, [r["f1"] for r in results], width, label="F1-Score (%)", color="#4ade80")
plt.ylim(90, 101)
plt.xticks(x, [f"{r['name']}\n({r['hidden']})" for r in results])
plt.ylabel("Persentase (%)")
plt.title("Perbandingan Kinerja 3 Konfigurasi Model BPNN", fontweight="bold")
for grp in (b1, b2):
    for bar in grp:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}%", ha="center", va="bottom", fontsize=9)
plt.legend()
plt.tight_layout()
plt.savefig("hasil_pengujian/05_perbandingan_model.png", dpi=150)
plt.close()

# ==========================================================
# 4. EVALUASI MODEL TERBAIK & CONFUSION MATRIX (BAB IV.5)
# ==========================================================
print(f"\n=== 4. EVALUASI MODEL TERBAIK: {best_cfg['name']} ({best_cfg['accuracy']}%) ===")
print(classification_report(y_test, best_pred, target_names=le.classes_))

cm = confusion_matrix(y_test, best_pred)
plt.figure(figsize=(11, 9))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Greens",
    xticklabels=le.classes_, yticklabels=le.classes_, cbar=False
)
plt.title(f"Confusion Matrix — {best_cfg['name']} (Akurasi {best_cfg['accuracy']}%)", fontweight="bold")
plt.xlabel("Prediksi Model")
plt.ylabel("Label Aktual")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("hasil_pengujian/06_confusion_matrix.png", dpi=150)
plt.close()

# ==========================================================
# 5. SIMPAN MODEL TERBAIK + SAMPEL UJI UNTUK APLIKASI FLASK
# ==========================================================
presets = {}
for crop in ["rice", "coffee", "maize", "watermelon"]:
    c_idx = int(np.where(le.classes_ == crop)[0][0])
    pos = np.where(y_test == c_idx)[0][0]
    presets[crop] = [round(float(v), 2) for v in X_test[pos]]

bundle = {
    "model": best_model,
    "scaler": scaler,
    "label_encoder": le,
    "features": FEATURES,
    "experiments": results,
    "best_model_info": best_cfg,
    "presets": presets,
    "dataset_info": {
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "num_classes": int(len(le.classes_)),
    },
}
with open("model/bpnn_bundle.pkl", "wb") as f:
    pickle.dump(bundle, f)

print("\nSelesai! 6 grafik tersimpan di hasil_pengujian/ dan model di model/bpnn_bundle.pkl")