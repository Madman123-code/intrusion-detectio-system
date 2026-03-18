from flask import Flask, render_template, Response, request, redirect
import cv2
import numpy as np
import os
from logger import log_event

from detector import detect_objects
from intrusion import is_inside_zone
from utils.draw import draw_boxes, draw_zone
from face_recognize import recognize_face

app = Flask(__name__)

# ---------------------------
# Folders
# ---------------------------
UPLOAD_FOLDER = "uploads"
DATASET_FOLDER = "dataset"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATASET_FOLDER, exist_ok=True)

# ---------------------------
# Zone
# ---------------------------
zone = np.array([(100,100), (500,100), (500,400), (100,400)])

# ---------------------------
# Camera
# ---------------------------
camera = cv2.VideoCapture(0)


def generate_frames():
    global camera

    while True:
        success, frame = camera.read()
        if not success:
            break

        # ---------------------------
        # YOLO Detection
        # ---------------------------
        detections = detect_objects(frame)

        # ---------------------------
        # Face Recognition
        # ---------------------------
        faces = recognize_face(frame)

        # ---------------------------
        # Draw Objects
        # ---------------------------
        frame = draw_boxes(frame, detections)
        frame = draw_zone(frame, zone)

        # ---------------------------
        # Draw Faces
        # ---------------------------
        authorized_present = False

        for (x, y, w, h, name) in faces:
            if name != "Unknown":
                color = (0, 255, 0)
                authorized_present = True
            else:
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # ---------------------------
        # Smart Intrusion Logic
        # ---------------------------
        alerts = []

        for obj in detections:
            bbox = obj["bbox"]
            label = obj["label"]

            if is_inside_zone(bbox, zone):
                if not authorized_present:
                    alerts.append(f"{label} in restricted zone!")

        # ---------------------------
        # Show Alerts
        # ---------------------------
        for i, alert in enumerate(alerts):
            cv2.putText(frame, alert, (10, 30 + i*30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        if not authorized_present and len(faces) > 0:
            cv2.putText(frame, "ALERT: Unauthorized Person!",
                        (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0,0,255), 2)

        # ---------------------------
        # Encode frame
        # ---------------------------
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# ---------------------------
# Routes
# ---------------------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')
@app.route('/logs')
def view_logs():
    try:
        with open("logs.csv", "r") as file:
            logs = file.readlines()
        return "<br>".join(logs)
    except:
        return "No logs available"


# ---------------------------
# Upload Route
# ---------------------------
@app.route('/upload', methods=['POST'])
def upload():
    name = request.form['name']
    file = request.files['file']

    if file and name:
        person_path = os.path.join(DATASET_FOLDER, name)
        os.makedirs(person_path, exist_ok=True)

        file_path = os.path.join(person_path, file.filename)
        file.save(file_path)

    return redirect('/')


# ---------------------------
# Release Camera on Exit
# ---------------------------
import atexit

def release_camera():
    global camera
    if camera.isOpened():
        camera.release()
        print("Camera released")

atexit.register(release_camera)


# ---------------------------
# Run App
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)