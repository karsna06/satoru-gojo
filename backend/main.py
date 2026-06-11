import os
import json
import base64
import shutil
import csv
from io import StringIO
from datetime import datetime
import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from database import init_db, get_db_connection
from face_service import FaceService

# Initialize app and database
app = FastAPI(title="Face Recognition API")
init_db()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directory Setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "profiles")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Serve static profiles
app.mount("/profiles", StaticFiles(directory=UPLOAD_DIR), name="profiles")

# Initialize face service
face_service = FaceService()

# Predefined persons
PREDEFINED_NAMES = [
    "Gokul Krishna",
    "Bhavan Sri",
    "Bhavadharani",
    "Karsna",
    "Hasini"
]

# State tracker to prevent database spamming (cooldown of 5 seconds for history logs of same person)
last_logged_time = {}

class SettingsUpdate(BaseModel):
    threshold: float

@app.on_event("startup")
async def startup_event():
    # Make sure DB is healthy
    init_db()

@app.get("/api/persons")
def get_persons():
    """Returns enrollment status of the 5 predefined persons."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name, image_path, enrolled_at FROM enrolled_persons")
    rows = cursor.fetchall()
    conn.close()

    enrolled = {row["name"]: {"image_path": f"/profiles/{os.path.basename(row['image_path'])}", "enrolled_at": row["enrolled_at"]} for row in rows}
    
    result = []
    for name in PREDEFINED_NAMES:
        if name in enrolled:
            result.append({
                "name": name,
                "is_enrolled": True,
                "image_url": enrolled[name]["image_path"],
                "enrolled_at": enrolled[name]["enrolled_at"]
            })
        else:
            result.append({
                "name": name,
                "is_enrolled": False,
                "image_url": None,
                "enrolled_at": None
            })
    return result

@app.post("/api/enroll")
async def enroll_person(name: str = Form(...), file: UploadFile = File(...)):
    """Enrolls a predefined person using an uploaded reference photo."""
    if name not in PREDEFINED_NAMES:
        raise HTTPException(status_code=400, detail="Invalid name. Name must be one of the predefined 5 persons.")

    # Read image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file format.")

    # Detect faces
    faces = face_service.detect_faces(image)
    if len(faces) == 0:
        raise HTTPException(status_code=400, detail="No face detected in the image. Please upload a clear photo of your face.")
    if len(faces) > 1:
        raise HTTPException(status_code=400, detail="Multiple faces detected. Please upload an image with only one face.")

    # Extract embedding
    face_box = faces[0]
    try:
        embedding = face_service.get_embedding(image, face_box)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate embedding: {str(e)}")

    # Save reference image
    filename = f"{name.replace(' ', '_').lower()}.jpg"
    filepath = os.path.join(UPLOAD_DIR, filename)
    
    # Write file locally
    cv2.imwrite(filepath, image)

    # Store in Database
    conn = get_db_connection()
    cursor = conn.cursor()
    embedding_json = json.dumps(embedding.tolist())
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute(
        "INSERT OR REPLACE INTO enrolled_persons (name, image_path, embedding, enrolled_at) VALUES (?, ?, ?, ?)",
        (name, filepath, embedding_json, now)
    )
    conn.commit()
    conn.close()

    return {
        "name": name,
        "is_enrolled": True,
        "image_url": f"/profiles/{filename}",
        "enrolled_at": now
    }

@app.delete("/api/persons/{name}")
def unenroll_person(name: str):
    """Deletes the enrolled person's record and their saved photo."""
    if name not in PREDEFINED_NAMES:
        raise HTTPException(status_code=400, detail="Invalid name.")

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT image_path FROM enrolled_persons WHERE name = ?", (name,))
    row = cursor.fetchone()

    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Person is not enrolled.")

    image_path = row["image_path"]
    if os.path.exists(image_path):
        try:
            os.remove(image_path)
        except Exception:
            pass

    cursor.execute("DELETE FROM enrolled_persons WHERE name = ?", (name,))
    conn.commit()
    conn.close()

    return {"message": f"Successfully unenrolled {name}"}

@app.get("/api/settings")
def get_settings():
    """Retrieves threshold settings."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM settings WHERE key = 'threshold'")
    row = cursor.fetchone()
    conn.close()
    threshold = float(row["value"]) if row else 0.363
    return {"threshold": threshold}

@app.post("/api/settings")
def update_settings(payload: SettingsUpdate):
    """Updates the recognition distance threshold."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('threshold', ?)", (str(payload.threshold),))
    conn.commit()
    conn.close()
    return {"threshold": payload.threshold, "message": "Threshold updated successfully"}

@app.get("/api/history")
def get_history(limit: int = 50):
    """Retrieves history logs of face recognitions."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM recognition_history ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()

    history = []
    for row in rows:
        history.append({
            "id": row["id"],
            "name": row["name"],
            "confidence": row["confidence"],
            "timestamp": row["timestamp"],
            "image_path": row["image_path"]
        })
    return history

@app.get("/api/export")
def export_history():
    """Exports the history logs as a CSV file."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name, confidence, timestamp FROM recognition_history ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    conn.close()

    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["Name", "Confidence Score", "Timestamp"])
    
    for row in rows:
        writer.writerow([row["name"], f"{row['confidence']:.3f}", row["timestamp"]])

    response = Response(content=output.getvalue(), media_type="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=recognition_history.csv"
    return response

# WebSocket Connection Manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

manager = ConnectionManager()

def get_enrolled_embeddings():
    """Loads all enrolled person embeddings from the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name, embedding FROM enrolled_persons")
    rows = cursor.fetchall()
    conn.close()

    embeddings = {}
    for row in rows:
        embeddings[row["name"]] = np.array(json.loads(row["embedding"]), dtype=np.float32)
    return embeddings

@app.websocket("/api/ws/webcam")
async def websocket_webcam(websocket: WebSocket):
    await manager.connect(websocket)
    
    # Local cache of enrolled embeddings
    enrolled_cache = get_enrolled_embeddings()
    
    # Load settings
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM settings WHERE key = 'threshold'")
    row = cursor.fetchone()
    conn.close()
    threshold = float(row["value"]) if row else 0.363

    try:
        while True:
            # Receive frame data (base64 string)
            data = await websocket.receive_text()
            payload = json.loads(data)
            frame_data = payload.get("image", "")
            
            # Allow client to update cache trigger
            if payload.get("refresh_cache", False):
                enrolled_cache = get_enrolled_embeddings()
                # Reload settings too
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute("SELECT value FROM settings WHERE key = 'threshold'")
                row = cursor.fetchone()
                conn.close()
                threshold = float(row["value"]) if row else 0.363
                continue

            if not frame_data:
                continue

            # Strip metadata prefix if present (e.g. data:image/jpeg;base64,)
            if "," in frame_data:
                header, frame_data = frame_data.split(",", 1)

            # Decode base64 image
            try:
                img_bytes = base64.b64decode(frame_data)
                nparr = np.frombuffer(img_bytes, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception:
                await websocket.send_json({"error": "Failed to decode frame"})
                continue

            if image is None:
                continue

            # Detect faces
            faces = face_service.detect_faces(image)
            results = []

            for face in faces:
                # Bounding box
                x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                
                # Check bounds
                if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
                    continue

                # Get embedding and recognize
                try:
                    embedding = face_service.get_embedding(image, face)
                    name, similarity = face_service.match_face(embedding, enrolled_cache, threshold)
                except Exception as e:
                    name, similarity = "Unknown Person", 0.0

                # Scale confidence to standard UI metric
                # Cosine similarity threshold standard is ~0.363. Maximum cosine similarity is 1.0.
                # If similarity >= threshold, we scale to range 60% to 100%.
                # If similarity < threshold, we scale to range 0% to 59%.
                if name != "Unknown Person":
                    scaled_confidence = 60 + ((similarity - threshold) / (1.0 - threshold)) * 40
                    scaled_confidence = min(100.0, max(60.0, scaled_confidence))
                else:
                    scaled_confidence = (max(0.0, similarity) / threshold) * 59
                    scaled_confidence = min(59.0, max(0.0, scaled_confidence))

                results.append({
                    "box": {"x": x, "y": y, "w": w, "h": h},
                    "name": name,
                    "confidence": round(scaled_confidence, 1),
                    "raw_score": round(similarity, 3)
                })

                # Insert to Recognition History DB with 5s cooldown
                now = datetime.now()
                should_log = False
                
                if name not in last_logged_time:
                    should_log = True
                else:
                    elapsed = (now - last_logged_time[name]).total_seconds()
                    if elapsed > 5.0:
                        should_log = True
                
                if should_log:
                    last_logged_time[name] = now
                    # Run DB logging asynchronously or directly
                    conn_log = get_db_connection()
                    cursor_log = conn_log.cursor()
                    cursor_log.execute(
                        "INSERT INTO recognition_history (name, confidence, timestamp) VALUES (?, ?, ?)",
                        (name, round(scaled_confidence, 1), now.strftime("%Y-%m-%d %H:%M:%S"))
                    )
                    conn_log.commit()
                    conn_log.close()

            # Send detection results back to client
            await websocket.send_json({
                "detections": results,
                "timestamp": datetime.now().isoformat()
            })

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        manager.disconnect(websocket)
        print("WebSocket Error:", e)

# Serve Frontend static files
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
