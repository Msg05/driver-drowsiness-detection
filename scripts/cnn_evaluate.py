import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

DATASET_DIR = "dataset"
MODEL_PATH = "models/cnn_model.h5"
OUT_DIR = "outputs/reports"

os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 64
BATCH_SIZE = 32

model = load_model(MODEL_PATH)

datagen = ImageDataGenerator(rescale=1./255)

gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

y_true = gen.classes
class_names = list(gen.class_indices.keys())

y_pred = model.predict(gen)
y_pred_cls = np.argmax(y_pred, axis=1)

# Accuracy
acc = np.mean(y_true == y_pred_cls)
print("CNN Accuracy:", acc)

# Report
report = classification_report(y_true, y_pred_cls, target_names=class_names)
print(report)

with open(os.path.join(OUT_DIR, "cnn_report.txt"), "w") as f:
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred_cls)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)
plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "cnn_confusion_matrix.png"))
plt.show()
