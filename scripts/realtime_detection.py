import cv2
import dlib
import numpy as np
import time
import os
import winsound
from scipy.spatial import distance

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import img_to_array

from fusion_basic import fused_decision

# ==================================================
# PATHS
# ==================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREDICTOR_PATH = os.path.join(BASE_DIR, "models", "shape_predictor_68_face_landmarks.dat")
CNN_MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn_model.h5")

# ==================================================
# LOAD MODELS
# ==================================================
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)

cnn = load_model(CNN_MODEL_PATH)
feature_extractor = Model(
    inputs=cnn.inputs,
    outputs=cnn.layers[-2].output
)

CLASS_NAMES = ["open_eye", "closed_eye", "no_yawn", "yawn"]

# ==================================================
# GEOMETRY FUNCTIONS
# ==================================================
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[2], mouth[10])
    B = distance.euclidean(mouth[4], mouth[8])
    C = distance.euclidean(mouth[0], mouth[6])
    return (A + B) / (2.0 * C)

def head_down_ratio(nose, chin):
    return distance.euclidean(nose, chin)

# ==================================================
# THRESHOLDS (LOCKED)
# ==================================================
EAR_THRESH = 0.23
MAR_THRESH = 0.75
HEAD_DOWN_THRESH = 38

DROWSY_TIME = 1.5
SLEEP_TIME = 3.0

# ==================================================
# STATE
# ==================================================
eye_close_start = None
last_beep = 0
state_text = "Awake"
color = (0, 255, 0)

# ==================================================
# CAMERA (ROBUST)
# ==================================================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

print("Press ESC to exit")

# ==================================================
# LOOP
# ==================================================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    if len(faces) == 0:
        cv2.imshow("Driver Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # Use largest face only (stable)
    face = max(faces, key=lambda r: r.width() * r.height())

    shape = predictor(gray, face)
    pts = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])

    left_eye = pts[42:48]
    right_eye = pts[36:42]
    mouth = pts[48:68]
    nose = pts[30]
    chin = pts[8]

    ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
    mar = mouth_aspect_ratio(mouth)
    head = head_down_ratio(nose, chin)

    now = time.time()

    # ==================================================
    # PRIMARY GEOMETRY LOGIC
    # ==================================================
    geometry_state = "Awake"

    if ear < EAR_THRESH:
        if eye_close_start is None:
            eye_close_start = now
        elapsed = now - eye_close_start

        if elapsed >= SLEEP_TIME:
            geometry_state = "Sleeping"
        elif elapsed >= DROWSY_TIME:
            geometry_state = "Drowsy"

    elif mar > MAR_THRESH or head < HEAD_DOWN_THRESH:
        geometry_state = "Drowsy"
        eye_close_start = None
    else:
        eye_close_start = None

    # ==================================================
    # WEIGHTED FUSION (SECONDARY)
    # Skip CNN if already Sleeping
    # ==================================================
    fusion_state = 0

    if geometry_state != "Sleeping":
        h, w = frame.shape[:2]
        x1, y1 = max(0, face.left()), max(0, face.top())
        x2, y2 = min(w, face.right()), min(h, face.bottom())
        face_img = frame[y1:y2, x1:x2]

        if face_img.size > 0:
            face_img = cv2.resize(face_img, (64, 64))
            face_img = face_img.astype("float32") / 255.0
            face_img = img_to_array(face_img)
            face_img = np.expand_dims(face_img, axis=0)

            features = feature_extractor.predict(face_img, verbose=0)

            fusion_state, _, _ = fused_decision(
                features=features,
                ear=ear,
                mar=mar,
                class_names=CLASS_NAMES
            )

    # ==================================================
    # FINAL DECISION
    # ==================================================
    if geometry_state == "Sleeping":
        state_text = "Sleeping"
        color = (0, 0, 255)
        if now - last_beep > 2:
            winsound.Beep(1200, 1000)
            last_beep = now

    elif geometry_state == "Drowsy" or fusion_state == 1:
        state_text = "Drowsy"
        color = (0, 165, 255)
        if now - last_beep > 3:
            winsound.Beep(800, 400)
            last_beep = now

    else:
        state_text = "Awake"
        color = (0, 255, 0)

    # ==================================================
    # DISPLAY
    # ==================================================
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cv2.putText(frame, state_text, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)

    cv2.putText(frame, f"EAR: {ear:.2f}", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(frame, f"MAR: {mar:.2f}", (30, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(frame, f"HEAD: {head:.1f}", (30, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
