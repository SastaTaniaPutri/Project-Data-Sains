import json
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

with open("model/bpnn_bundle.pkl", "rb") as f:
    BUNDLE = pickle.load(f)

MODEL = BUNDLE["model"]
SCALER = BUNDLE["scaler"]
LE = BUNDLE["label_encoder"]
FEATURES = BUNDLE["features"]
EXPERIMENTS = BUNDLE["experiments"]
BEST_INFO = BUNDLE["best_model_info"]
PRESETS = BUNDLE["presets"]
DATASET_INFO = BUNDLE["dataset_info"]

# Muat dataset asli untuk Tab Dataset & EDA
DF = pd.read_csv("data/Crop_recommendation.csv")
DF.columns = [c.strip() for c in DF.columns]
DF["label"] = DF["label"].astype(str).str.strip().str.lower()

# Statistik deskriptif 7 fitur
desc = DF[FEATURES].describe().round(2)
STATS_ROWS = []
for col in FEATURES:
    STATS_ROWS.append({
        "fitur": col,
        "min": float(desc.loc["min", col]),
        "q25": float(desc.loc["25%", col]),
        "median": float(desc.loc["50%", col]),
        "mean": float(desc.loc["mean", col]),
        "std": float(desc.loc["std", col]),
        "q75": float(desc.loc["75%", col]),
        "max": float(desc.loc["max", col]),
    })

# Rata-rata parameter per jenis tanaman (22 kelas)
CROP_MEANS = DF.groupby("label")[FEATURES].mean().round(2).reset_index().to_dict(orient="records")
ALL_CROPS = sorted(DF["label"].unique().tolist())

CROP_META = {
    "apple": {"id": "Apel", "desc": "Optimal di suhu sejuk dengan kadar fosfor & kalium tinggi serta curah hujan sedang."},
    "banana": {"id": "Pisang", "desc": "Membutuhkan suhu hangat, kelembapan tinggi, serta pasokan nitrogen dan kalium yang baik."},
    "blackgram": {"id": "Kacang Hitam", "desc": "Cocok di suhu hangat dengan curah hujan rendah-sedang dan pH tanah netral."},
    "chickpea": {"id": "Kacang Arab", "desc": "Ideal di iklim lebih kering dengan kelembapan rendah dan curah hujan sedang."},
    "coconut": {"id": "Kelapa", "desc": "Subur di daerah tropis lembap dengan suhu hangat dan curah hujan tinggi."},
    "coffee": {"id": "Kopi", "desc": "Membutuhkan nitrogen tinggi, curah hujan cukup tinggi, serta pH agak asam hingga netral."},
    "cotton": {"id": "Kapas", "desc": "Optimal pada nitrogen tinggi, suhu hangat, kelembapan sedang-tinggi, dan hujan sedang."},
    "grapes": {"id": "Anggur", "desc": "Memerlukan kadar fosfor dan kalium sangat tinggi dengan curah hujan rendah-sedang."},
    "jute": {"id": "Yute", "desc": "Tumbuh baik di iklim tropis lembap dengan curah hujan tinggi dan nitrogen cukup."},
    "kidneybeans": {"id": "Kacang Merah", "desc": "Cocok pada iklim sejuk-sedang dengan kelembapan rendah dan tanah sedikit asam."},
    "lentil": {"id": "Lentil", "desc": "Adaptif terhadap curah hujan rendah, kelembapan sedang, dan fosfor cukup."},
    "maize": {"id": "Jagung", "desc": "Membutuhkan nitrogen tinggi, suhu hangat, kelembapan sedang, dan curah hujan seimbang."},
    "mango": {"id": "Mangga", "desc": "Optimal di iklim tropis hangat dengan kelembapan sedang dan curah hujan menengah."},
    "mothbeans": {"id": "Kacang Moth", "desc": "Tahan kondisi kering dengan suhu hangat, kelembapan sedang, dan curah hujan rendah."},
    "mungbean": {"id": "Kacang Hijau", "desc": "Tumbuh baik pada suhu hangat, kelembapan cukup tinggi, dan hujan rendah-sedang."},
    "muskmelon": {"id": "Melon", "desc": "Membutuhkan nitrogen tinggi, kelembapan tinggi, suhu hangat, dan curah hujan rendah."},
    "orange": {"id": "Jeruk", "desc": "Optimal pada suhu sedang, kelembapan tinggi, hujan menengah, dan pH netral."},
    "papaya": {"id": "Pepaya", "desc": "Subur di suhu tropis hangat, kelembapan sangat tinggi, dan curah hujan melimpah."},
    "pigeonpeas": {"id": "Kacang Gude", "desc": "Cocok di suhu hangat dengan kelembapan sedang serta hujan menengah-tinggi."},
    "pomegranate": {"id": "Delima", "desc": "Optimal di suhu sejuk-sedang, kelembapan tinggi, pH netral, dan hujan menengah."},
    "rice": {"id": "Padi", "desc": "Membutuhkan curah hujan tinggi, kelembapan udara tinggi, dan ketersediaan nitrogen memadai."},
    "watermelon": {"id": "Semangka", "desc": "Ideal pada nitrogen tinggi, suhu hangat, kelembapan tinggi, dan curah hujan rendah."},
}


def analisis_kondisi(n, temp, hum, ph, rain):
    tags = []
    if ph < 5.8:
        tags.append(f"Tanah Asam (pH {ph:.1f})")
    elif ph > 7.5:
        tags.append(f"Tanah Basa (pH {ph:.1f})")
    else:
        tags.append(f"pH Netral ({ph:.1f})")

    if rain >= 150:
        tags.append("Curah Hujan Tinggi")
    elif rain <= 65:
        tags.append("Curah Hujan Rendah")
    else:
        tags.append("Curah Hujan Sedang")

    if temp >= 28:
        tags.append(f"Iklim Hangat ({temp:.1f}°C)")
    elif temp <= 20:
        tags.append(f"Iklim Sejuk ({temp:.1f}°C)")
    else:
        tags.append(f"Suhu Moderat ({temp:.1f}°C)")

    if n >= 80:
        tags.append("Nitrogen Tinggi")
    elif hum >= 80:
        tags.append("Kelembapan Tinggi")
    return tags


@app.route("/")
def index():
    return render_template(
        "index.html",
        experiments=EXPERIMENTS,
        best=BEST_INFO,
        dataset_info=DATASET_INFO,
        stats_rows=STATS_ROWS,
        crop_means=CROP_MEANS,
        all_crops=ALL_CROPS,
        crop_meta=CROP_META,
        presets_json=json.dumps(PRESETS),
    )


@app.route("/hasil/<path:filename>")
def serve_hasil(filename):
    """Menampilkan file gambar hasil EDA & evaluasi dari folder hasil_pengujian/."""
    return send_from_directory("hasil_pengujian", filename)


@app.route("/api/dataset")
def api_dataset():
    """Mengembalikan baris dataset yang difilter berdasarkan tanaman dan batas baris."""
    crop = request.args.get("crop", "all").strip().lower()
    limit = min(int(request.args.get("limit", 50)), 200)
    sub = DF if crop == "all" else DF[DF["label"] == crop]
    rows = sub.head(limit).round(2).to_dict(orient="records")
    return jsonify({
        "total_filtered": int(len(sub)),
        "showing": len(rows),
        "rows": rows,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        vals = [
            float(data["N"]),
            float(data["P"]),
            float(data["K"]),
            float(data["temperature"]),
            float(data["humidity"]),
            float(data["ph"]),
            float(data["rainfall"]),
        ]
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Semua 7 parameter input wajib berupa angka valid."}), 400

    x_scaled = SCALER.transform([vals])
    probs = MODEL.predict_proba(x_scaled)[0]
    top_idx = np.argsort(probs)[::-1][:5]

    top5 = []
    for idx in top_idx:
        lbl = LE.classes_[idx]
        meta = CROP_META.get(lbl, {"id": lbl, "desc": "Rekomendasi berdasarkan profil tanah dan iklim."})
        top5.append({
            "label": lbl,
            "nama_id": meta["id"],
            "prob": round(float(probs[idx]) * 100, 2),
        })

    utama = top5[0]
    utama_meta = CROP_META.get(utama["label"], {"id": utama["label"], "desc": ""})
    return jsonify({
        "prediction": utama["nama_id"],
        "label_en": utama["label"],
        "confidence": utama["prob"],
        "description": utama_meta["desc"],
        "conditions": analisis_kondisi(vals[0], vals[3], vals[4], vals[5], vals[6]),
        "top5": top5,
    })


if __name__ == "__main__":
    print("Aplikasi AgroBPNN berjalan di http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)