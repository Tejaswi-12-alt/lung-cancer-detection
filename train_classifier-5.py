import os
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

from utils.preprocessing import preprocess_image
from utils.segmentation import segment_lung
from utils.radiomics_features import extract_features

dataset_path = "dataset"

X = []
y = []

for label in ["benign","malignant"]:

    folder = os.path.join(dataset_path,label)

    for file in os.listdir(folder):

        img_path = os.path.join(folder,file)

        img = preprocess_image(img_path)

        segmented = segment_lung(img)

        features = extract_features(segmented)

        X.append(features)

        if label == "benign":
            y.append(0)
        else:
            y.append(1)

X = np.array(X)
y = np.array(y)

# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# scale features
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# train SVM with RBF kernel
model = SVC(kernel='rbf', probability=True, class_weight='balanced')

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))

pickle.dump(model, open("models/svm_model.pkl","wb"))
pickle.dump(scaler, open("models/scaler.pkl","wb"))