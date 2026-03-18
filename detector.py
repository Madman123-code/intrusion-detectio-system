from ultralytics import YOLO

# Load YOLO model (auto-downloads if not present)
model = YOLO("yolov8n.pt")


def detect_objects(frame):
    results = model(frame, conf=0.5)

    detections = []

    for r in results:
        for box in r.boxes:
            try:
                cls = int(box.cls[0])
                label = model.names[cls]

                # Detect only important objects
                if label in ["person", "car", "motorbike", "bus", "truck"]:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    detections.append({
                        "label": label,
                        "bbox": (x1, y1, x2, y2)
                    })

            except:
                continue

    # Debug (optional)
    # print("Detections:", detections)

    return detections