import cv2
from ultralytics import YOLO

# Allowed objects for project
ALLOWED_OBJECTS = [
    "person",
    "laptop",
    "chair",
    "bottle",
    "cell phone",
    "backpack"
]

# Load YOLO model
model = YOLO("yolov8s.pt")
# Open webcam
cap = cv2.VideoCapture(0)

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect objects
    results = model(frame, conf=0.45, iou=0.5)

    for r in results:
        for box in r.boxes:

            cls = int(box.cls[0])
            label = model.names[cls]

            # Ignore unwanted objects
            if label not in ALLOWED_OBJECTS:
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            # Label + confidence
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,0),
                2
            )

    cv2.imshow("Real-Time Object Detection", frame)

    # Exit with ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()