import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

DATASET_DIR = "dataset"
CNN_MODEL_PATH = "models/cnn_model.h5"
PCA_PATH = "models/pca.pkl"
SVM_PATH = "models/svm_model.pkl"
OUT_DIR = "outputs/reports"

os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 64
BATCH_SIZE = 32

cnn = load_model(CNN_MODEL_PATH)
feature_extractor = Model(inputs=cnn.inputs,
                          outputs=cnn.layers[-2].output)

pca = joblib.load(PCA_PATH)
svm = joblib.load(SVM_PATH)

datagen = ImageDataGenerator(rescale=1./255)

gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

features = feature_extractor.predict(gen, verbose=1)
features_pca = pca.transform(features)

y_true = gen.classes
class_names = list(gen.class_indices.keys())

y_pred = svm.predict(features_pca)

# Accuracy
acc = np.mean(y_true == y_pred)
print("SVM Accuracy:", acc)

# Report
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

with open(os.path.join(OUT_DIR, "svm_report.txt"), "w") as f:
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)
plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "svm_confusion_matrix.png"))
plt.show()
