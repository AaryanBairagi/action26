# app.py
# Flask API: loads model.pkl ONCE at startup and serves predictions.
# No training happens here.

from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model.pkl")
print("Model loaded from model.pkl")

FEATURES = ["area", "bedrooms", "bathrooms", "age"]   # must match train.py


@app.route("/")
def home():
    return render_template("index.html")


# Simple check used by the GitHub Actions smoke test
@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}

    try:
        row = pd.DataFrame([[float(data[f]) for f in FEATURES]], columns=FEATURES)
    except (KeyError, ValueError, TypeError):
        return jsonify({"error": "Please send numbers for: " + ", ".join(FEATURES)}), 400

    price = model.predict(row)[0]
    return jsonify({"predicted_price": round(float(price), 2)})


if __name__ == "__main__":
    # Port 5001 because macOS uses 5000 for AirPlay
    app.run(host="0.0.0.0", port=5001)
