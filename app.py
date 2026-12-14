"""Aplikasi web Prediksi Harga Jual Motor Bekas (Tugas Besar Machine Learning Part 3).

Backend Flask memuat model .pth hasil Google Colab (Part 2) dan menyediakan
API prediksi untuk antarmuka HTML/CSS/JavaScript.
"""
import os
import warnings

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, render_template, request

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model_harga_motor.pth")
# Kurs 1 INR = Rp. Ubah nilainya di sini (atau lewat environment variable KURS_INR_IDR).
KURS_INR_IDR = float(os.environ.get("KURS_INR_IDR", 190))

app = Flask(__name__)

# File .pth berisi pipeline scikit-learn (preprocessing + model) dan metadata,
# sehingga perlu weights_only=False. Hanya muat file model milik sendiri.
ARTIFACT = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
PIPELINE = ARTIFACT["pipeline"]
REF_YEAR = int(ARTIFACT["ref_year"])
CATEGORIES = ARTIFACT["categories"]
MODELS_BY_BRAND = ARTIFACT.get("models_by_brand", {})
USE_TYPE = "motor_type" in ARTIFACT["cat_cols"]


def predict_price_inr(brand, motor_type, year, km, seller_type, owner, ex_showroom=None):
    age = max(1, REF_YEAR - int(year) + 1)
    row = pd.DataFrame([{
        "age": age,
        "km_driven": float(km),
        "ex_showroom_price": np.nan if ex_showroom in (None, "") else float(ex_showroom),
        "brand": brand,
        "motor_type": motor_type,
        "seller_type": seller_type,
        "owner": owner,
    }])
    return float(np.expm1(PIPELINE.predict(row))[0])


@app.route("/")
def index():
    return render_template(
        "index.html",
        brands=sorted(CATEGORIES.get("brand", [])),
        seller_types=CATEGORIES.get("seller_type", []),
        owners=CATEGORIES.get("owner", []),
        ref_year=REF_YEAR,
        model_name=ARTIFACT.get("model_name", "-"),
        metrics={k: v * KURS_INR_IDR if k != "Test R2" else v for k, v in ARTIFACT.get("metrics", {}).items()},
        models_by_brand=MODELS_BY_BRAND if USE_TYPE else {},
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        year = int(data["year"])
        km = float(data["km"])
        brand = str(data["brand"])
        motor_type = str(data.get("motor_type") or "Standard")
        seller_type = str(data["seller_type"])
        owner = str(data["owner"])
        ex_showroom = data.get("ex_showroom") or None
        if ex_showroom is not None:
            ex_showroom = float(ex_showroom) / KURS_INR_IDR  # input Rupiah -> INR (satuan model)
    except (KeyError, ValueError, TypeError):
        return jsonify(error="Input tidak lengkap atau format salah."), 400

    if not (1980 <= year <= REF_YEAR + 1):
        return jsonify(error=f"Tahun produksi harus antara 1980 dan {REF_YEAR + 1}."), 400
    if km < 0:
        return jsonify(error="Kilometer tidak boleh negatif."), 400
    if USE_TYPE and motor_type not in MODELS_BY_BRAND.get(brand, []):
        return jsonify(error="Pilih jenis motor yang sesuai dengan merek."), 400

    inr = predict_price_inr(brand, motor_type, year, km, seller_type, owner, ex_showroom)
    inr = max(inr, 0.0)
    return jsonify(
        price_idr=round(inr * KURS_INR_IDR),
        model=ARTIFACT.get("model_name", "-"),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
