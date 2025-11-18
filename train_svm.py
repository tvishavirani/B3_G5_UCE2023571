print("FILE STARTED")

import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATA_DIR = "data/train"
IMG_SIZE = 48

# emotion labels
emotion_dict = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "neutral": 4,
    "sad": 5,
    "surprise": 6
}

X = []
y = []

print("Loading images...")

# Debug: show each folder count
for label in emotion_dict:
    folder_path = os.path.join(DATA_DIR, label)
    print(label, "→", len(os.listdir(folder_path)), "images")

# Load images properly
for label in emotion_dict:
    folder = os.path.join(DATA_DIR, label)
    class_id = emotion_dict[label]

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print("Bad file skipped:", img_path)
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Flatten 48x48 → 2304
        img_flat = img.flatten()

        X.append(img_flat)
        y.append(class_id)

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

# Normalize
X = X / 255.0

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training SVM...")
svm = SVC(kernel='linear', probability=False, max_iter=50)



svm.fit(X_train, y_train)

print("Predicting...")
y_pred = svm.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("SVM Accuracy:", acc)

# save model
import joblib
joblib.dump(svm, "svm_model.pkl")
print("SVM model saved!")
