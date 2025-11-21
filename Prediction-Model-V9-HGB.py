import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

# =========================================
# 1. CONFIGURATION
# =========================================
TRAIN_DATA_PATH = "Train.csv"
MODEL_SAVE_PATH = "wifi_location_hgb.joblib"

# =========================================
# 2. LOAD & PREPROCESS DATA
# =========================================
print(f"Loading dataset from {TRAIN_DATA_PATH}...")
df = pd.read_csv(TRAIN_DATA_PATH)

LABEL_COLS = ["Area", "Floor"]

# Stable feature ordering (critical for Android ONNX)
feature_cols = sorted([c for c in df.columns if c not in LABEL_COLS])

X = df[feature_cols].copy()

# Replace missing values and clamp RSSI range
X = X.fillna(-110).clip(lower=-110, upper=-20)

# Combined string label for single-output model
y_combined_str = df["Floor"].astype(str) + "_" + df["Area"].astype(str)

le_combined = LabelEncoder()
y_combined = le_combined.fit_transform(y_combined_str)

# =========================================
# 3. TRAIN-TEST SPLIT
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_combined,
    test_size=0.2,
    random_state=42,
    stratify=y_combined
)

print("Data split completed ✓")

# =========================================
# 4. TRAIN MODEL (HistGradientBoostingClassifier)
# =========================================
print("Training HistGradientBoostingClassifier...")

model = HistGradientBoostingClassifier(
    learning_rate=0.1,
    max_depth=10,         # balanced depth → fast inference
    max_iter=200,         # shallow & fast
    min_samples_leaf=20,  # smooth noise
    random_state=42
)

model.fit(X_train, y_train)

print("Training completed ✓")

# =========================================
# 5. EVALUATION
# =========================================
print("Evaluating model...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")

# =========================================
# 6. SAVE MODEL + METADATA
# =========================================
joblib.dump({
    "model": model,
    "label_encoder": le_combined,
    "feature_cols": feature_cols
}, MODEL_SAVE_PATH)

print(f"Model saved to {MODEL_SAVE_PATH} ✓")
print("Done.")