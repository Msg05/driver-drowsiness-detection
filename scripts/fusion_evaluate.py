import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

from fusion_basic import fused_decision

# --------------------------------
# Paths
# --------------------------------
DATASET_DIR = "dataset"
CNN_MODEL_PATH = "models/cnn_model.h5"
OUT_DIR = "outputs/reports"

os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 64
BATCH_SIZE = 32

CLASS_NAMES = ["open_eye", "closed_eye", "no_yawn", "yawn"]

# --------------------------------
# Load CNN feature extractor
# --------------------------------
cnn = load_model(CNN_MODEL_PATH)
feature_extractor = Model(
    inputs=cnn.inputs,
    outputs=cnn.layers[-2].output
)

datagen = ImageDataGenerator(rescale=1./255)

gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

features = feature_extractor.predict(gen, verbose=1)
y_true_raw = gen.classes

# --------------------------------
# Collapse ground truth (binary)
# --------------------------------
y_true = np.array([
    0 if CLASS_NAMES[c] in ["open_eye", "no_yawn"] else 1
    for c in y_true_raw
])

# --------------------------------
# Fusion prediction
# --------------------------------
y_pred = []

for feat in features:
    state, _, _ = fused_decision(
        features=feat.reshape(1, -1),
        ear=0.2,   # neutral values for offline eval
        mar=0.5,
        class_names=CLASS_NAMES
    )
    y_pred.append(state)

y_pred = np.array(y_pred)

# --------------------------------
# Accuracy
# --------------------------------
acc = np.mean(y_true == y_pred)
print("Fusion Accuracy:", acc)

# --------------------------------
# Classification Report
# --------------------------------
report = classification_report(
    y_true,
    y_pred,
    target_names=["Non-Drowsy", "Drowsy"]
)

print(report)

with open(os.path.join(OUT_DIR, "fusion_report.txt"), "w") as f:
    f.write(report)

# --------------------------------
# Confusion Matrix (SAVE IMAGE)
# --------------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Non-Drowsy", "Drowsy"],
    yticklabels=["Non-Drowsy", "Drowsy"]
)

plt.title("Fusion Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(os.path.join(OUT_DIR, "fusion_confusion_matrix.png"))
plt.show()
