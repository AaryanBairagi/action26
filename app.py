from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model.pkl")
print("Model loaded from model.pkl")

FEATURES = ["area", "bedrooms", "bathrooms", "age"]


# Home page -> shows templates/index.html
@app.route("/")
def home():
    return render_template("index.html")


# Prediction endpoint -> the page sends JSON here
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()  # e.g. {"area": 1200, "bedrooms": 2, "bathrooms": 2, "age": 5}

    try:
        # Put the values in a 1-row table with the SAME column names used in training
        row = pd.DataFrame([[float(data[f]) for f in FEATURES]], columns=FEATURES)
    except (KeyError, ValueError, TypeError):
        return jsonify({"error": "Please send numbers for: " + ", ".join(FEATURES)}), 400

    price = model.predict(row)[0]
    return jsonify({"predicted_price": round(float(price), 2)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8100, debug=True)
