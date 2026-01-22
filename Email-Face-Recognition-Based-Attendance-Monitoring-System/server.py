from fastapi import FastAPI, Request, Form, Query
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, StreamingResponse, RedirectResponse
import cv2
import pickle
import numpy as np
import os
import datetime
import time
import pandas as pd
import json
from core import FaceAuthSystem, Config, DBManager

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize System with Advanced ML
print("🚀 Starting Server with Advanced AI Models...")
system = FaceAuthSystem()
templates = Jinja2Templates(directory="templates")

# Camera Global
camera = None

def get_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    return camera

# Capture State
capture_state = {
    "active": False,
    "id": None,
    "name": None,
    "count": 0,
    "total": 20,
    "status": "Idle"
}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})

@app.get("/login")
async def login_page():
    return RedirectResponse(url="/")

@app.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    if system.verify_login(username, password):
        # In a real app, use sessions/JWT. For now, we'll just redirect to dashboard.
        response = RedirectResponse(url="/dashboard", status_code=303)
        return response
    return templates.TemplateResponse("login.html", {"request": request, "error": "Invalid Credentials"})

@app.post("/signup")
async def signup(request: Request, username: str = Form(...), password: str = Form(...), confirm_password: str = Form(...)):
    if password != confirm_password:
        return templates.TemplateResponse("login.html", {"request": request, "error": "Passwords do not match!"})
    
    success, msg = system.register_user(username, password)
    
    if success:
        return templates.TemplateResponse("login.html", {"request": request, "success": f"{msg}. Please sign in."})
    else:
        return templates.TemplateResponse("login.html", {"request": request, "error": msg})

@app.get("/logout")
async def logout():
     global camera
     if camera:
         camera.release()
         camera = None
     return RedirectResponse(url="/")

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})

@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})

@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    settings = {
        "email_sender": Config.EMAIL_SENDER,
        "cooldown": Config.COOLDOWN_MINUTES,
        "threshold": Config.RECOGNITION_THRESHOLD,
        "detector": Config.DETECTOR_TYPE,
        "recognizer": Config.RECOGNIZER_TYPE
    }
    return templates.TemplateResponse("settings.html", {"request": request, "settings": settings})

# --- API ENDPOINTS ---

@app.get("/api/stats")
async def get_stats():
    return system.get_stats()

@app.get("/api/attendance")
async def get_attendance(search: str = Query(None), limit: int = 50):
    conn = DBManager.get_connection()
    try:
        # Construct query carefully to handle different schemas during migration
        query = "SELECT * FROM attendance"
        params = []
        if search:
            query += " WHERE name LIKE ? OR id LIKE ?"
            params = [f"%{search}%", f"%{search}%"]
        query += " ORDER BY date DESC, time DESC LIMIT ?"
        params.append(limit)
        
        df = pd.read_sql_query(query, conn, params=params)
        return df.to_dict(orient='records')
    except Exception as e:
        print(f"Error fetching attendance: {e}")
        return []
    finally:
        conn.close()

@app.post("/api/start_capture")
async def start_capture(id: str = Form(...), name: str = Form(...)):
    global capture_state
    if capture_state["active"]:
        return {"status": "error", "message": "Capture already in progress"}
    
    # Verify ID is integer
    try:
        int_id = int(id)
    except ValueError:
        return {"status": "error", "message": "ID must be a number"}
        
    capture_state.update({
        "active": True,
        "id": int_id,
        "name": name,
        "count": 0,
        "status": "Starting Capture..."
    })
    return {"status": "success"}

@app.get("/api/status")
async def get_status():
    return capture_state

@app.post("/api/train")
async def train_model():
    success, msg = system.train_model()
    return {"status": "success" if success else "error", "message": msg}

@app.post("/api/send_email")
async def send_email(email: str = Form(...)):
    success, msg = system.send_attendance_email(email)
    return {"status": "success" if success else "error", "message": msg}

def gen_frames():
    cam = get_camera()
    global capture_state
    
    while True:
        success, frame = cam.read()
        if not success:
            break
        else:
            # If capturing for training
            if capture_state["active"]:
                faces = system.detector.detect_faces(frame)
                
                for face in faces:
                    x, y, w, h = face['box']
                    
                    # Quality Check
                    face_img = frame[y:y+h, x:x+w]
                    quality = system.quality_check.assess_quality(face_img)
                    
                    color = (0, 255, 0) if quality['is_quality_ok'] else (0, 0, 255)
                    cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                    
                    if quality['is_quality_ok']:
                        capture_state["count"] += 1
                        # Save with Name.ID.Count.jpg format
                        save_name = f"{capture_state['name']}.{capture_state['id']}.{capture_state['count']}.jpg"
                        cv2.imwrite(os.path.join(Config.TRAINING_IMAGE_DIR, save_name), face_img)
                        cv2.putText(frame, f"Captured: {capture_state['count']}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    else:
                        issues = ", ".join(quality['issues'][:1])
                        cv2.putText(frame, f"Bad Quality: {issues}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                capture_state["status"] = f"Captured {capture_state['count']}/{capture_state['total']}"
                
                if capture_state["count"] >= capture_state["total"]:
                    capture_state["active"] = False
                    capture_state["status"] = "Capture Complete. Training Required."
                    system.update_student(capture_state['id'], capture_state['name'])
            
            # Recognition Mode
            else:
                # Use the complete pipeline
                results = system.process_frame(frame)
                
                for res in results:
                    x, y, w, h = res['box']
                    name = res['name']
                    conf = res['confidence']
                    liveness = res['liveness']
                    quality = res['quality']
                    
                    # Color coding
                    # Green: Recognized & Live
                    # Yellow: Unknown or Low Confidence
                    # Red: Spoof Detected
                    
                    if not liveness['is_live']:
                        color = (0, 0, 255) # Red for Spoof
                        status_text = "FAKE / SPOOF"
                    elif name != "Unknown":
                        color = (0, 255, 0) # Green for Recognized Live
                        status_text = f"{name} ({conf:.0%})"
                    else:
                        color = (0, 255, 255) # Yellow for Unknown
                        status_text = "Unknown"
                    
                    # Draw Box
                    cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                    
                    # Draw Main Label
                    cv2.putText(frame, status_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    
                    # Draw Details (Liveness Score)
                    live_conf = liveness.get('confidence', 0)
                    cv2.putText(frame, f"Live: {live_conf:.0f}%", (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                    
                    # Draw Landmarks if available
                    # (This data isn't propagated in process_frame but available if we modified return)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
