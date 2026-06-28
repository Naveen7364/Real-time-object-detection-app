import streamlit as st
import cv2
from ultralytics import YOLO
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Real-Time Object Detection System",
    page_icon="📡",
    layout="wide"
)

# ---------------- SESSION STATE ----------------
if "run_camera" not in st.session_state:
    st.session_state.run_camera = False

# ---------------- CSS ----------------
st.markdown("""
<style>
.stApp { background-color: #f4f6f9; }

/* Header */
.header {
    background: #0f172a;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 20px;
}
.header h1 { color: white; margin-bottom: 5px; }
.header p { color: #cbd5e1; margin: 0; }

/* Panels */
.panel {
    background: white;
    padding: 16px;
    border-radius: 12px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.08);
}

/* Status */
.status-green {
    background:#16a34a;
    color:white;
    padding:10px;
    border-radius:8px;
    text-align:center;
    font-weight:600;
}

.status-yellow {
    background:#f59e0b;
    color:white;
    padding:10px;
    border-radius:8px;
    text-align:center;
    font-weight:600;
}

.status-red {
    background:#dc2626;
    color:white;
    padding:10px;
    border-radius:8px;
    text-align:center;
    font-weight:600;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0f172a;
}

section[data-testid="stSidebar"] * {
    color: white;
}

/* Buttons */
section[data-testid="stSidebar"] button {
    border-radius: 10px;
    height: 45px;
    font-weight: 700;
}

/* Start button */
section[data-testid="stSidebar"] button:first-of-type {
    background: #22c55e;
    color: white;
}

/* Stop button */
section[data-testid="stSidebar"] button:last-of-type {
    background: #ef4444;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="header">
    <h1>📡 Real-Time Object Detection System</h1>
    <p>AI Monitoring Application using YOLO & Computer Vision</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Control Panel")

if st.sidebar.button("▶ Start Monitoring"):
    st.session_state.run_camera = True

if st.sidebar.button("⏹ Stop Monitoring"):
    st.session_state.run_camera = False

confidence = st.sidebar.slider(
    "Detection Confidence",
    0.3, 0.8, 0.5, 0.05
)

st.sidebar.markdown("---")

st.sidebar.subheader("📦 Example Objects")
st.sidebar.markdown("""
- 👤 Person  
- 💻 Laptop  
- 🪑 Chair  
- 🧴 Bottle  
- 📱 Mobile Phone  
- 🎒 Backpack  
""")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")   # fast model

model = load_model()

# ---------------- MAIN LAYOUT ----------------
left, right = st.columns([4,1])

with left:
    st.markdown("<div class='panel'><h3>📷 Live Camera Feed</h3></div>", unsafe_allow_html=True)
    video_box = st.empty()

with right:
    st.markdown("<div class='panel'><h3>📊 System Status</h3></div>", unsafe_allow_html=True)
    status_box = st.empty()

# ---------------- CAMERA LOGIC ----------------
if st.session_state.run_camera:

    status_box.markdown(
        "<div class='status-green'>🟢 Monitoring Active</div>",
        unsafe_allow_html=True
    )

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)

    last_boxes = []

    while cap.isOpened() and st.session_state.run_camera:

        ret, frame = cap.read()
        if not ret:
            status_box.markdown(
                "<div class='status-red'>❌ Camera Error</div>",
                unsafe_allow_html=True
            )
            break

        # YOLO detection
        results = model(frame, conf=0.55, iou=0.35, max_det=20)

        last_boxes = []

        for r in results:
            for box in r.boxes:

                cls = int(box.cls[0])
                label = model.names[cls]
                score = float(box.conf[0])

                x1,y1,x2,y2 = map(int,box.xyxy[0])

                last_boxes.append((x1,y1,x2,y2,label,score))

        # Draw boxes
        for (x1,y1,x2,y2,label,score) in last_boxes:

            cv2.rectangle(frame,(x1,y1),(x2,y2),(255,100,0),2)

            cv2.putText(
                frame,
                f"{label} {score:.2f}",
                (x1,y1-8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255,100,0),
                2
            )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        video_box.image(frame, use_container_width=True)

        time.sleep(0.01)

    cap.release()

    status_box.markdown(
        "<div class='status-yellow'>🟡 Monitoring Stopped</div>",
        unsafe_allow_html=True
    )