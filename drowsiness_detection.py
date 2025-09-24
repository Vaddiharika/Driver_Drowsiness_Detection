import cv2
import dlib
import numpy as np
from scipy.spatial import distance
from collections import deque
import os  # For Mac alert

# ------------------- Helper Functions -------------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def get_eye_landmarks(facial_landmarks):
    left_eye = [facial_landmarks.part(i) for i in range(36, 42)]
    right_eye = [facial_landmarks.part(i) for i in range(42, 48)]
    return np.array([(p.x, p.y) for p in left_eye]), np.array([(p.x, p.y) for p in right_eye])

# ------------------- Load Models -------------------
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# ------------------- Parameters -------------------
SEQUENCE_LENGTH = 15  # Smooth over 15 frames (~0.5s)
EAR_SEQUENCE = deque(maxlen=SEQUENCE_LENGTH)
CALIBRATION_FRAMES = 100

# ------------------- Calibration -------------------
print("Calibrating... Keep your eyes open normally")
cap = cv2.VideoCapture(0)
calibration_ears = []

for i in range(CALIBRATION_FRAMES):
    ret, frame = cap.read()
    if not ret:
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    for face in faces:
        landmarks = predictor(gray, face)
        left_eye, right_eye = get_eye_landmarks(landmarks)
        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2
        calibration_ears.append(ear)

cap.release()
EAR_THRESHOLD = np.mean(calibration_ears) * 0.8  # 80% of normal EAR
print(f"Calibration done. EAR_THRESHOLD set to {EAR_THRESHOLD:.3f}")

# ------------------- Start Detection -------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)
        left_eye, right_eye = get_eye_landmarks(landmarks)
        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2

        EAR_SEQUENCE.append(ear)
        smoothed_ear = np.mean(EAR_SEQUENCE)

        # Check if smoothed EAR is below threshold
        if smoothed_ear < EAR_THRESHOLD:
            cv2.putText(frame, "DROWSY!", (50,100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 3)
            os.system('say "Wake up!"')

        cv2.putText(frame, f'EAR: {smoothed_ear:.2f}', (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)

    cv2.imshow("Driver Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
