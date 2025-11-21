import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# =========================================
# 1. CONFIGURATION
# =========================================
TRAIN_DATA_PATH = "Train.csv"
MODEL_SAVE_PATH = "wifi_location_model.joblib"

# =========================================
# 2. LOAD & PREPROCESS DATA
# =========================================
print(f"Loading dataset from {TRAIN_DATA_PATH}...")
df = pd.read_csv(TRAIN_DATA_PATH)

LABEL_COLS = ["Area", "Floor"]

# enforce stable feature ordering (critical for Android ONNX)
feature_cols = sorted([c for c in df.columns if c not in LABEL_COLS])

X = df[feature_cols].copy()

# Preprocessing: missing → -110, clamp RSSI range
X = X.fillna(-110)
X = X.clip(lower=-110, upper=-20)

# Combined label for fast ONNX inference
y_combined_str = df["Floor"].astype(str) + "_" + df["Area"].astype(str)

le_combined = LabelEncoder()
y_combined = le_combined.fit_transform(y_combined_str)

# =========================================
# 3. TRAIN-TEST SPLIT
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_combined, test_size=0.2, random_state=42, stratify=y_combined
)

print("Data split completed ✅")

# =========================================
# 4. TRAIN MODEL (Optimized for Android)
# =========================================
print("Training RandomForest model...")

rf = RandomForestClassifier(
    n_estimators=150,        # reduced from 300 → smaller ONNX, faster inference
    max_depth=20,            # prevents oversized trees, boosts generalization
    min_samples_leaf=2,      # reduces overfitting
    max_features="sqrt",     # standard best-practice; improves accuracy
    n_jobs=-1,
    random_state=42
)

rf.fit(X_train, y_train)
print("Training completed ✅")

# =========================================
# 5. EVALUATION
# =========================================
print("Evaluating model...")
y_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")

# =========================================
# 6. SAVE MODEL + METADATA
# =========================================
joblib.dump({
    "model": rf,
    "label_encoder": le_combined,
    "feature_cols": feature_cols   # must be used on Android
}, MODEL_SAVE_PATH)

print(f"\nModel saved to: {MODEL_SAVE_PATH} ✅")
print("Done.")