import os
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from sklearn.metrics import accuracy_score

# ===============================
# PATHS
# ===============================
DATASET_DIR = "dataset"
CNN_MODEL_PATH = "models/cnn_model.h5"
SVM_PATH = "models/svm_model.pkl"
PCA_PATH = "models/pca.pkl"

OUT_PLOT_DIR = "outputs/plots"
OUT_MODEL_DIR = "models"
os.makedirs(OUT_PLOT_DIR, exist_ok=True)

# ===============================
# LOAD MODELS
# ===============================
cnn = tf.keras.models.load_model(CNN_MODEL_PATH)
svm = joblib.load(SVM_PATH)
pca = joblib.load(PCA_PATH)

# CNN feature extractor (IMPORTANT)
feature_extractor = Model(
    inputs=cnn.inputs,
    outputs=cnn.layers[-2].output
)

CLASS_NAMES = ["open_eye", "closed_eye", "no_yawn", "yawn"]

# ===============================
# LOAD VALIDATION DATA
# ===============================
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.25)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(64, 64),
    batch_size=64,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# ===============================
# CNN PROBABILITIES
# ===============================
cnn_probs = cnn.predict(val_gen, verbose=1)

# ===============================
# SVM PROBABILITIES (CORRECT WAY)
# ===============================
features = feature_extractor.predict(val_gen, verbose=1)
features_pca = pca.transform(features)
svm_probs = svm.predict_proba(features_pca)

# ===============================
# COLLAPSE TO BINARY (DROWSY / NON-DROWSY)
# ===============================
y_true = np.array([
    0 if CLASS_NAMES[c] in ["open_eye", "no_yawn"] else 1
    for c in val_gen.classes
])

# Probability of DROWSY
cnn_drowsy = (
    cnn_probs[:, CLASS_NAMES.index("closed_eye")] +
    cnn_probs[:, CLASS_NAMES.index("yawn")]
)

svm_drowsy = (
    svm_probs[:, CLASS_NAMES.index("closed_eye")] +
    svm_probs[:, CLASS_NAMES.index("yawn")]
)

# ===============================
# GRID SEARCH FOR ALPHA
# ===============================
alphas = np.linspace(0, 1, 21)
accuracies = []

for alpha in alphas:
    fused_score = alpha * cnn_drowsy + (1 - alpha) * svm_drowsy
    preds = (fused_score >= 0.5).astype(int)
    acc = accuracy_score(y_true, preds)
    accuracies.append(acc)

best_alpha = alphas[np.argmax(accuracies)]

# ===============================
# SAVE RESULTS
# ===============================
with open(os.path.join(OUT_MODEL_DIR, "best_alpha.txt"), "w") as f:
    f.write(str(best_alpha))

plt.plot(alphas, accuracies, marker="o")
plt.xlabel("Alpha (CNN weight)")
plt.ylabel("Validation Accuracy")
plt.title("CNN–SVM Fusion Alpha Grid Search")
plt.grid(True)
plt.savefig(os.path.join(OUT_PLOT_DIR, "fusion_alpha_grid.png"))
plt.show()

print("BEST ALPHA:", best_alpha)
