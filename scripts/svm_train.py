import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import shuffle

# Paths
DATASET_DIR = "dataset"
CNN_MODEL_PATH = "models/cnn_model.h5"
PCA_PATH = "models/pca.pkl"
SVM_PATH = "models/svm_model.pkl"
REPORT_DIR = "outputs/reports"

os.makedirs(REPORT_DIR, exist_ok=True)

IMG_SIZE = 64
BATCH_SIZE = 64
MAX_SAMPLES = 10000   # HARD LIMIT FOR SPEED

# Load CNN
cnn = load_model(CNN_MODEL_PATH)
feature_extractor = Model(
    inputs=cnn.inputs,
    outputs=cnn.layers[-2].output
)

# Load data
datagen = ImageDataGenerator(rescale=1.0 / 255)

gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

labels = gen.classes
class_names = list(gen.class_indices.keys())

# Feature extraction
print("Extracting CNN features...")
features = feature_extractor.predict(gen, verbose=1)

# Subsample for speed
features, labels = shuffle(features, labels, random_state=42)
features = features[:MAX_SAMPLES]
labels = labels[:MAX_SAMPLES]

# PCA
print("Applying PCA...")
pca = PCA(n_components=64, random_state=42)
features_pca = pca.fit_transform(features)
joblib.dump(pca, PCA_PATH)
print("Saved PCA")

# SVM (FAST)
print("Training SVM (this will take a few minutes)...")
svm = SVC(kernel="linear", C=1.0, probability=True)
svm.fit(features_pca, labels)
joblib.dump(svm, SVM_PATH)
print("Saved SVM")

# Evaluation
preds = svm.predict(features_pca)

report = classification_report(labels, preds, target_names=class_names)
with open(os.path.join(REPORT_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

cm = confusion_matrix(labels, preds)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "confusion_matrix.png"))
plt.show()
