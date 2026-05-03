import os
import pickle
import numpy as np

from sklearn.metrics import classification_report, confusion_matrix

from utils.preprocessing import preprocess_image
from utils.segmentation import segment_lung
from utils.radiomics_features import extract_features

# -----------------------------
# LOAD MODEL
# -----------------------------
model = pickle.load(open("models/svm_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# -----------------------------
# TEST DATA FOLDER
# -----------------------------
base_folder = "aug_test"   # OR "test_images"

y_true = []
y_pred = []

print("\n🔍 Predictions:\n")

# -----------------------------
# LOOP THROUGH DATA
# -----------------------------
for label, folder in enumerate(["benign", "malignant"]):

    folder_path = os.path.join(base_folder, folder)

    for file in sorted(os.listdir(folder_path)):

        if not file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        path = os.path.join(folder_path, file)

        # preprocessing
        img = preprocess_image(path)

        # segmentation
        segmented = segment_lung(img)

        # feature extraction
        features = extract_features(segmented)

        # handle NaN
        features = np.nan_to_num(features)

        # scaling
        features = scaler.transform([features])

        # prediction probabilities
        prob = model.predict_proba(features)

        benign_prob = prob[0][0]
        malignant_prob = prob[0][1]

        # threshold-based prediction
        if malignant_prob > 0.45:
            pred = 1
            result = "MALIGNANT"
        else:
            pred = 0
            result = "BENIGN"

        # store results
        y_pred.append(pred)
        y_true.append(label)

        # print each prediction
        print(file, "→", result,
              "| benign:", round(benign_prob, 3),
              "| malignant:", round(malignant_prob, 3))

# # -----------------------------
# # RESULTS
# # -----------------------------
# print("\n📊 Classification Report:\n")
# print(classification_report(y_true, y_pred, target_names=["Benign", "Malignant"]))

print("\n📊 Confusion Matrix:\n")
cm = confusion_matrix(y_true, y_pred)
print(cm)