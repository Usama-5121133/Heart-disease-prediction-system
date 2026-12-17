"""
BACKEND (Flask API). Also serves the frontend page.
Endpoints:
  GET  /               -> frontend/index.html
  GET  /api/features   -> form fields (built from the dataset columns)
  POST /api/predict    -> {"probability": 0.37, "risk": "Moderate"}
  GET  /api/metrics    -> model comparison table + list of graphs
  GET  /plots/<file>   -> graph images
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
app = Flask(__name__, static_folder=str(ROOT / "frontend"), static_url_path="/static")

model = joblib.load(ROOT / "models" / "model.pkl")
with open(ROOT / "models" / "meta.json") as f:
    meta = json.load(f)


def risk_level(p):
    if p < 0.33:
        return "Low"
    if p < 0.66:
        return "Moderate"
    return "High"


@app.route("/")
def home():
    return send_from_directory(ROOT / "frontend", "index.html")


@app.route("/plots/<path:name>")
def plots(name):
    return send_from_directory(ROOT / "outputs" / "plots", name)


@app.route("/api/features")
def features():
    return jsonify(meta["features"])


@app.route("/api/metrics")
def metrics():
    return jsonify({"best_model": meta["best_model"], "n_rows": meta["n_rows"],
                    "metrics": meta["metrics"], "plots": meta["plots"]})


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        row = {}
        for ft in meta["features"]:
            val = data.get(ft["name"])
            row[ft["name"]] = float(val) if ft["type"] == "number" else str(val)
        prob = float(model.predict_proba(pd.DataFrame([row]))[0][1])
        return jsonify({"probability": prob, "risk": risk_level(prob)})
    except Exception as e:
        return jsonify({"error": f"Please check your inputs: {e}"}), 400
