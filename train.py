# train.py
# Runs inside GitHub Actions every time new data is pushed.
#   1. Read data/housing.csv
#   2. Train a model
#   3. Check it is good enough (otherwise stop the pipeline)
#   4. Save it as model.pkl  -> Docker copies this into the image

import sys
import json
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

DATA_PATH = "data/housing.csv"
MODEL_PATH = "model.pkl"
FEATURES = ["area", "bedrooms", "bathrooms", "age"]   # must match app.py
TARGET = "price"
MIN_R2 = 0.5   # if the model scores lower than this, the pipeline fails

# ---- 1. Load data ----
df = pd.read_csv(DATA_PATH)
print("Data loaded:", df.shape)

missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    print("ERROR: CSV is missing columns:", missing)
    sys.exit(1)   # non-zero exit = GitHub Actions marks the step as failed

df = df.dropna(subset=FEATURES + [TARGET])
X = df[FEATURES]
y = df[TARGET]

# ---- 2. Train ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)

# ---- 3. Evaluate ----
preds = model.predict(X_test)
r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)
print(f"R2 score: {r2:.3f}   MAE: {mae:,.0f}")

if r2 < MIN_R2:
    print(f"ERROR: R2 {r2:.3f} is below {MIN_R2}. Not saving this model.")
    sys.exit(1)

# ---- 4. Save model + metrics ----
joblib.dump(model, MODEL_PATH)
with open("metrics.json", "w") as f:
    json.dump({"r2": round(r2, 4), "mae": round(mae, 2), "rows": len(df)}, f, indent=2)

print("Model saved to", MODEL_PATH)
