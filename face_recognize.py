import cv2
import numpy as np
import os

# Check if model exists
if not os.path.exists("face_model.yml") or not os.path.exists("labels.npy"):
    print("ERROR: Train model first using face_train.py")
    exit()

# Load model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("face_model.yml")

# Load labels
label_map = np.load("labels.npy", allow_pickle=True).item()

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def recognize_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    results = []

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]

        # Skip invalid faces
        if roi is None or roi.size == 0:
            continue

        # Resize properly
        try:
            roi = cv2.resize(roi, (200, 200))
        except:
            continue

        # Predict safely
        try:
            label, confidence = recognizer.predict(roi)
        except:
            continue

        # Handle label safely
        name = label_map.get(label, "Unknown")

        # Adjust threshold
        if confidence > 120:
            name = "Unknown"

        results.append((x, y, w, h, name))

    return results