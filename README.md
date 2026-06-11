# Aegis - Real-Time AI Face Recognition System

Aegis is a production-grade, real-time face recognition web application. It uses **OpenCV's DNN module** with state-of-the-art deep learning models for face detection and recognition, paired with a modern React-based glassmorphism dashboard.

---

## Key Features

1. **Predefined Registry**: Supports 5 predefined user profiles (Gokul Krishna, Bhavan Sri, Bhavadharani, Karsna, and Hasini) with drag-and-drop face enrollment.
2. **Ultra-Low Latency**: Uses OpenCV DNN **YuNet** (detection) and **SFace** (recognition) ONNX models running locally. Face matching completes in **<50ms** with frame rates exceeding **20 FPS** over WebSockets.
3. **WebSocket Frame Streaming**: Avoids heavy HTTP POST polling by streaming frames over WebSockets directly to the backend.
4. **Interactive Dashboard**:
   - **Live Monitoring**: Web camera stream overlayed with bounding boxes and matching tags in real time.
   - **Log Registry**: Historical record of matches with search, filter, and CSV exports.
   - **Threshold Control**: Adjust matching thresholds dynamically using a slider.
   - **Audio Alert**: Optional audio alert chime when an enrolled person is detected.
5. **No compilation/heavy dependency**: Bypasses heavy deep learning frameworks (TensorFlow/PyTorch) and compiled libraries (`dlib`/`CMake`), running purely on OpenCV and standard Python packages.

---

## Directory Structure

```
├── backend/
│   ├── data/
│   │   └── profiles/          # Enrolled reference photos
│   ├── models/
│   │   ├── face_detection_yunet_2023mar.onnx      # YuNet detector
│   │   └── face_recognition_sface_2021dec.onnx   # SFace embedder
│   ├── database.py            # SQLite database schema/initialization
│   ├── face_service.py        # OpenCV face recognition service
│   ├── main.py                # FastAPI server (API & WebSockets)
│   └── static/
│       └── index.html         # React + Tailwind Dashboard Single-Page app
└── README.md                  # This file
```

---

## Prerequisites

- Python 3.10+ (tested on Python 3.14)
- Internet connection (on first run to download model weights)
- Web camera

---

## Getting Started

### 1. Clone & Setup Workspace
Navigate to the directory:
```bash
cd "c:\Users\Karsna N\face recognition"
```

### 2. Install Dependencies
Run the following command to install the required libraries:
```bash
pip install fastapi opencv-python-headless python-multipart uvicorn
```

### 3. Launch the Application
Start the FastAPI server (it automatically handles downloading the model files and serving the frontend):
```bash
python backend/main.py
```

Open your browser and navigate to:
**[http://localhost:8000](http://localhost:8000)**

---

## Architecture Design

### YuNet Face Detection
- A lightweight, fast CNN face detector designed for edge devices.
- It returns bounding boxes and 5 facial landmarks (left eye, right eye, nose tip, left mouth corner, right mouth corner) used for face alignment.

### SFace Face Recognition
- A 128-dimensional embedding extractor trained on face similarity task.
- Compares embeddings using **Cosine Similarity**:
  - A value of `1.0` means identical.
  - SFace standard threshold is `0.363`. If cosine similarity score is above this value, it classifies the detection as the registered user; otherwise it returns "Unknown Person".
