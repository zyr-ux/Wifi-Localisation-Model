import joblib
import json
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# =========================================
# 1. LOAD TRAINED MODEL BUNDLE
# =========================================
MODEL_PATH = "wifi_location_model.joblib"

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
label_encoder = bundle["label_encoder"]
feature_cols = bundle["feature_cols"]

n_features = len(feature_cols)

print(f"Loaded model bundle:")
print(f"- Total features: {n_features}")
print(f"- Total classes: {len(label_encoder.classes_)}")
print("OK\n")

# =========================================
# 2. EXPORT ONNX MODEL
# =========================================
print("Converting model to ONNX...")

initial_type = [("input", FloatTensorType([None, n_features]))]

onnx_model = convert_sklearn(
    model,
    initial_types=initial_type,
    target_opset=12  # recommended for Android / mobile
)

ONNX_OUTPUT_PATH = "wifi_location_model.onnx"

with open(ONNX_OUTPUT_PATH, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"Saved ONNX model → {ONNX_OUTPUT_PATH}")

# =========================================
# 3. EXPORT FEATURE COLUMN ORDERING
# =========================================
FEATURES_JSON_PATH = "feature_cols.json"

with open(FEATURES_JSON_PATH, "w") as f:
    json.dump(feature_cols, f, indent=2)

print(f"Saved feature column list → {FEATURES_JSON_PATH}")

# =========================================
# 4. EXPORT LABEL DECODER CLASSES
# =========================================
LABELS_JSON_PATH = "labels.json"

labels_list = label_encoder.classes_.tolist()

with open(LABELS_JSON_PATH, "w") as f:
    json.dump(labels_list, f, indent=2)

print(f"Saved label decoding map → {LABELS_JSON_PATH}")

# =========================================
# 5. DONE
# =========================================
print("\nAll files generated successfully:")
print(f"- {ONNX_OUTPUT_PATH}")
print(f"- {FEATURES_JSON_PATH}")
print(f"- {LABELS_JSON_PATH}")
print("\nMove these three files into your Android app assets folder.")