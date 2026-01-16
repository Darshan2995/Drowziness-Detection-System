# drowsiness_detection.py

import os
import cv2
import time
import numpy as np
import winsound
from collections import deque
from tensorflow.keras.models import load_model  # type: ignore
from tensorflow.keras.utils import img_to_array  # type: ignore
import mediapipe as mp
import logging
import tensorflow as tf
import warnings

# -----------------------------
# TensorFlow setup
# -----------------------------
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", category=UserWarning,
                        message="SymbolDatabase.GetPrototype() is deprecated.*")
tf.get_logger().setLevel(logging.ERROR)
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# -----------------------------
# Load CNN model
# -----------------------------
MODEL_PATH = r"C:\Users\Darshan\OneDrive\Desktop\mainnnn projecttt\drowsiness_cnn_model.h5"
model = load_model(MODEL_PATH, compile=False)
CLASSES = ["awake", "Closed_Eyes", "Drowsy", "no_yawn",
           "Non_Drowsy", "Open_Eyes", "sleepy", "yawn"]
LABEL_ALIASES = {
    "Closed_Eyes": "Drowsy",
    "sleepy": "Drowsy",
    "yawn": "Drowsy",
    "no_yawn": "Non_Drowsy",
    "Open_Eyes": "Non_Drowsy",
    "awake": "Non_Drowsy"
}

# -----------------------------
# Mediapipe setup
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.4
)

# -----------------------------
# Landmarks
# -----------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_IDX = [61, 291, 81, 311, 78, 308]

# -----------------------------
# Parameters
# -----------------------------
ALERT_THRESHOLD = 4.0        # seconds before alert
ALARM_INTERVAL = 2.0         # seconds between beeps
FRAME_SKIP = 2               # skip frames for performance
CONFIDENCE_THRESHOLD = 0.7   # CNN confidence
SMOOTHING_FRAMES = 30
MAR_YAWN_THRESHOLD = 0.7     # mouth aspect ratio for yawn

# -----------------------------
# Globals
# -----------------------------
EAR_THRESHOLD = None
drowsy_start = None
total_drowsy_time = 0
last_beep_time = 0
pred_buffer = deque(maxlen=SMOOTHING_FRAMES)
ear_buffer = deque(maxlen=SMOOTHING_FRAMES)
eye_closed_counter = 0
cnn_drowsy_counter = 0
yawn_counter = 0

# -----------------------------
# Helper functions
# -----------------------------
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio(landmarks, eye_points):
    pts = [np.array([landmarks[p].x, landmarks[p].y]) for p in eye_points]
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C)

def compute_mar(landmarks, mouth_idx):
    pts = [np.array([landmarks[p].x, landmarks[p].y]) for p in mouth_idx]
    return (np.linalg.norm(pts[1]-pts[5]) + np.linalg.norm(pts[2]-pts[4])) / (2.0*np.linalg.norm(pts[0]-pts[3]))

def predict_cnn(face_img):
    try:
        img = cv2.resize(face_img, (64,64))
        img = img_to_array(img)/255.0
        img = np.expand_dims(img, axis=0)
        preds = model.predict(img, verbose=0)
        class_idx = np.argmax(preds)
        label = CLASSES[class_idx]
        confidence = preds[0][class_idx]
        if confidence < CONFIDENCE_THRESHOLD:
            label = "awake"
        return LABEL_ALIASES.get(label, label), confidence
    except:
        return "Non_Drowsy", 0.0

# -----------------------------
# EAR Calibration (with beep guidance)
# -----------------------------
def calibrate_ear(calibration_time=10, target_accuracy=0.7):
    global EAR_THRESHOLD
    cap = cv2.VideoCapture(0)
    open_ears, close_ears = [], []

    # Step 1: Eyes open
    print("[INFO] Calibration started. Keep eyes OPEN for 10 seconds.")
    winsound.Beep(1500, 700)
    start_time = time.time()
    while time.time()-start_time < calibration_time:
        ret, frame = cap.read()
        if not ret: continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            ear = (eye_aspect_ratio(landmarks, LEFT_EYE) + eye_aspect_ratio(landmarks, RIGHT_EYE))/2
            open_ears.append(ear)
        cv2.putText(frame, "Calibration: KEEP EYES OPEN", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.imshow("Calibration", frame)
        if cv2.waitKey(1) & 0xFF==ord('q'): break

    # Step 2: Eyes closed
    print("[INFO] Now keep eyes CLOSED for 10 seconds.")
    winsound.Beep(800, 700)
    start_time = time.time()
    while time.time()-start_time < calibration_time:
        ret, frame = cap.read()
        if not ret: continue
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            ear = (eye_aspect_ratio(landmarks, LEFT_EYE) + eye_aspect_ratio(landmarks, RIGHT_EYE))/2
            close_ears.append(ear)
        cv2.putText(frame, "Calibration: KEEP EYES CLOSED", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        cv2.imshow("Calibration", frame)
        if cv2.waitKey(1) & 0xFF==ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

    if not open_ears: open_ears=[0.3]
    if not close_ears: close_ears=[0.15]

    open_avg = np.mean(open_ears)
    close_avg = np.mean(close_ears)
    candidates = np.linspace(close_avg, open_avg, 50)
    all_samples = np.array(open_ears + close_ears)
    labels = np.array([0]*len(open_ears) + [1]*len(close_ears))
    best_thresh = close_avg + 0.25*(open_avg-close_avg)
    best_acc = 0

    for thresh in candidates:
        preds = (all_samples<thresh).astype(int)
        acc = (preds==labels).mean()
        if acc >= target_accuracy:
            best_thresh, best_acc = thresh, acc
            break

    EAR_THRESHOLD = best_thresh
    print(f"[INFO] Calibration complete → EAR={EAR_THRESHOLD:.3f} (acc≈{best_acc*100:.1f}%)")
    winsound.Beep(2000, 800)

# -----------------------------
# Alarm helper
# -----------------------------
def trigger_alarm():
    global last_beep_time
    if time.time() - last_beep_time >= ALARM_INTERVAL:
        try:
            print("[ALARM] Drowsiness detected! Beep alert.")
            winsound.Beep(2000, 1200)
        except:
            print("[ALARM] Beep fallback.")
        last_beep_time = time.time()

# -----------------------------
# Main Video Loop
# -----------------------------
def generate_frames(mode="vehicle"):
    global drowsy_start, total_drowsy_time, last_beep_time
    global ear_buffer

    if EAR_THRESHOLD is None:
        calibrate_ear(calibration_time=10, target_accuracy=0.7)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1
        if frame_count % FRAME_SKIP != 0: continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        label, confidence, ear_avg, mar = "No Face", 0, 0, 0
        is_drowsy = False

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            h, w, _ = frame.shape

            # EAR
            leftEAR = eye_aspect_ratio(landmarks, LEFT_EYE)
            rightEAR = eye_aspect_ratio(landmarks, RIGHT_EYE)
            ear_avg = (leftEAR + rightEAR)/2
            ear_buffer.append(ear_avg)
            smooth_ear = np.mean(ear_buffer)
            ear_drowsy = smooth_ear < EAR_THRESHOLD

            # MAR
            mar = compute_mar(landmarks, MOUTH_IDX)
            yawn = mar > MAR_YAWN_THRESHOLD

            # CNN
            x_coords = [int(lm.x*w) for lm in landmarks]
            y_coords = [int(lm.y*h) for lm in landmarks]
            x_min, y_min = max(0,min(x_coords)), max(0,min(y_coords))
            x_max, y_max = min(w,max(x_coords)), min(h,max(y_coords))
            if (y_max-y_min)>50 and (x_max-x_min)>50:
                face_crop = frame[y_min:y_max, x_min:x_max]
                label, confidence = predict_cnn(face_crop)
                cnn_drowsy = (label=="Drowsy" and confidence>CONFIDENCE_THRESHOLD)
            else:
                cnn_drowsy = False

            # Fusion (improved)
            is_drowsy = ear_drowsy or yawn or cnn_drowsy

        # Handle drowsy period
        if is_drowsy:
            if drowsy_start is None:
                drowsy_start = time.time()
            elif time.time()-drowsy_start >= ALERT_THRESHOLD:
                cv2.putText(frame, "⚠ DROWSY ⚠", (50,150),
                            cv2.FONT_HERSHEY_SIMPLEX,1.7,(0,0,255),5)
                if mode=="vehicle":
                    trigger_alarm()
        else:
            if drowsy_start is not None:
                elapsed = time.time() - drowsy_start
                if mode=="company":
                    total_drowsy_time += elapsed
                drowsy_start = None
                last_beep_time = 0

        # Draw info
        cv2.putText(frame,f"EAR:{ear_avg:.2f} MAR:{mar:.2f}",(20,70),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,0),2)
        cv2.putText(frame,f"Prediction:{label} ({confidence*100:.1f}%)",(20,100),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
        if mode=="company":
            cv2.putText(frame,f"Company Mode | Total Drowsy: {total_drowsy_time:.1f}s",
                        (20,40), cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,255),2)
        elif mode=="vehicle":
            cv2.putText(frame,f"Vehicle Mode",(20,40), cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n'+frame_bytes+b'\r\n')

    if drowsy_start is not None and mode=="company":
        total_drowsy_time += time.time() - drowsy_start
        drowsy_start = None

    cap.release()
    cv2.destroyAllWindows()

# -----------------------------
# Total Drowsy Time
# -----------------------------
def get_total_drowsy_time():
    global total_drowsy_time, drowsy_start
    if drowsy_start is not None:
        total_drowsy_time += time.time()-drowsy_start
        drowsy_start=None
    return round(total_drowsy_time,2)

# -----------------------------
# Standalone run
# -----------------------------
if __name__=="__main__":
    for frame_bytes in generate_frames(mode="vehicle"):
        nparr = np.frombuffer(frame_bytes.split(b'\r\n\r\n')[1].split(b'\r\n')[0], np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        cv2.imshow("Drowsiness Detection", img)
        if cv2.waitKey(1) & 0xFF==ord('q'): break
    cv2.destroyAllWindows()
    print(f"[INFO] Total drowsy time: {total_drowsy_time:.2f}s")
