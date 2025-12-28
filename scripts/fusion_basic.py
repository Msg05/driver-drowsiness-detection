import numpy as np
import joblib
import os

# ==================================================
# LOAD MODELS (ONCE)
# ==================================================
PCA = joblib.load("models/pca.pkl")
SVM = joblib.load("models/svm_model.pkl")

# ==================================================
# LOAD ALPHA (DATA-DRIVEN)
# ==================================================
ALPHA_PATH = "models/best_alpha.txt"

if os.path.exists(ALPHA_PATH):
    ALPHA = float(open(ALPHA_PATH).read().strip())
else:
    ALPHA = 0.6   # safe fallback

BETA = 0.25
GAMMA = 1.0 - (ALPHA + BETA)

# ==================================================
# CLASS COLLAPSE
# ==================================================
CLASS_MAP = {
    "open_eye": 0,
    "no_yawn": 0,
    "closed_eye": 1,
    "yawn": 1
}

# ==================================================
# FUSION FUNCTION
# ==================================================
def fused_decision(
    features,
    ear,
    mar,
    class_names,
    ear_thresh=0.23,
    mar_thresh=0.75,
    decision_thresh=0.5
):
    # PCA + SVM
    features_pca = PCA.transform(features)
    probs = SVM.predict_proba(features_pca)[0]

    pred_idx = int(np.argmax(probs))
    collapsed = CLASS_MAP[class_names[pred_idx]]

    # ML confidence
    P_svm = probs[pred_idx] if collapsed == 1 else (1 - probs[pred_idx])

    # Geometry normalization
    E = np.clip((ear_thresh - ear) / ear_thresh, 0, 1)
    M = np.clip((mar - mar_thresh) / mar_thresh, 0, 1)

    # Weighted fusion
    score = ALPHA * P_svm + BETA * E + GAMMA * M
    state = 1 if score >= decision_thresh else 0

    return state, score, {
        "alpha": ALPHA,
        "beta": BETA,
        "gamma": GAMMA
    }
