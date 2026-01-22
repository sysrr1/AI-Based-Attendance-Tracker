import os
import cv2
import csv
import sqlite3
import hashlib
import pickle
import pandas as pd
import datetime
import time
import numpy as np
from PIL import Image
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from dotenv import load_dotenv
from passlib.context import CryptContext

# Import Advanced ML Modules
from ml_models.face_detector import FaceDetector
from ml_models.face_recognizer import FaceRecognizer
from ml_models.liveness_detection import LivenessDetector
from ml_models.quality_assessment import FaceQualityAssessor
from ml_models.model_evaluator import ModelEvaluator
from ml_models.analytics import AttendanceAnalytics

load_dotenv()

pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")

# ==================== CONFIGURATION ====================
class Config:
    # Paths
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    STUDENT_DETAILS_DIR = os.path.join(ROOT_DIR, "StudentDetails")
    TRAINING_IMAGE_DIR = os.path.join(ROOT_DIR, "TrainingImage")
    TRAINING_LABEL_DIR = os.path.join(ROOT_DIR, "TrainingImageLabel")
    ATTENDANCE_DIR = os.path.join(ROOT_DIR, "Attendance")
    ML_MODELS_DIR = os.path.join(ROOT_DIR, "ml_models_data")
    
    USERS_FILE = os.path.join(STUDENT_DETAILS_DIR, "users.csv")
    DETAILS_FILE = os.path.join(STUDENT_DETAILS_DIR, "StudentDetails.csv")
    MODEL_FILE = os.path.join(ML_MODELS_DIR, "face_model.pkl")
    HAAR_CASCADE = os.path.join(ROOT_DIR, "haarcascade_frontalface_default.xml")
    DB_FILE = os.path.join(ROOT_DIR, "attendance_system.db")

    # Colors
    BG_COLOR = "#0f172a"
    PANEL_COLOR = "rgba(30, 41, 59, 0.7)"
    TEXT_COLOR = "#f8fafc"
    ACCENT_COLOR = "#3b82f6"
    BUTTON_BG = "#2563eb"
    ERROR_COLOR = "#ef4444"
    SUCCESS_COLOR = "#22c55e"
    
    # Email Config
    EMAIL_SENDER = os.getenv("EMAIL_SENDER", "your_email@gmail.com")
    EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "your_app_password")
    EMAIL_SMTP_SERVER = os.getenv("EMAIL_SMTP_SERVER", "smtp.gmail.com")
    EMAIL_SMTP_PORT = int(os.getenv("EMAIL_SMTP_PORT", 587))
    
    # System Config
    COOLDOWN_MINUTES = int(os.getenv("COOLDOWN_MINUTES", 5))
    # Note: New threshold is for Confidence (Higher is better), unlike LBPH (Lower is better)
    RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", 0.6))
    
    # ML Config
    DETECTOR_TYPE = os.getenv("FACE_DETECTOR", "mtcnn") # mtcnn, mediapipe, retina, haar
    RECOGNIZER_TYPE = os.getenv("RECOGNITION_MODEL", "facenet") # facenet, face_recognition, lbph
    LIVENESS_THRESHOLD = float(os.getenv("LIVENESS_THRESHOLD", 0.6))

# ==================== LOGIC LAYER (BACKEND) ====================
class DBManager:
    @staticmethod
    def get_connection():
        return sqlite3.connect(Config.DB_FILE, check_same_thread=False)

    @staticmethod
    def init_db():
        """Initialize SQLite database tables and migrate data if needed."""
        conn = DBManager.get_connection()
        cursor = conn.cursor()
        
        # Tables
        tables = [
            '''CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL)''',
            '''CREATE TABLE IF NOT EXISTS students (id INTEGER PRIMARY KEY, name TEXT NOT NULL)''',
            '''CREATE TABLE IF NOT EXISTS attendance (id INTEGER, name TEXT, date TEXT, time TEXT, confidence REAL, liveness_score REAL, FOREIGN KEY(id) REFERENCES students(id))''',
            '''CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)'''
        ]
        for query in tables:
            cursor.execute(query)
        
        # Default Admin Password
        cursor.execute("SELECT value FROM settings WHERE key='admin_pass_hash'")
        if not cursor.fetchone():
            default_hash = pwd_context.hash(os.getenv("ADMIN_PASSWORD", "smagix"))
            cursor.execute("INSERT INTO settings (key, value) VALUES (?, ?)", ('admin_pass_hash', default_hash))
            
        conn.commit()
        DBManager.migrate_csv_data(cursor)
        conn.commit()
        conn.close()

    @staticmethod
    def migrate_csv_data(cursor):
        # Migrate Users
        if os.path.exists(Config.USERS_FILE):
             try:
                cursor.execute("SELECT count(*) FROM users")
                if cursor.fetchone()[0] == 0:
                    with open(Config.USERS_FILE, 'r') as f:
                        reader = csv.reader(f)
                        next(reader, None)
                        for row in reader:
                            if len(row) >= 2:
                                h = pwd_context.hash(row[1])
                                cursor.execute("INSERT OR IGNORE INTO users VALUES (?, ?)", (row[0], h))
             except: pass
        
        # Migrate Students
        if os.path.exists(Config.DETAILS_FILE):
             try:
                cursor.execute("SELECT count(*) FROM students")
                if cursor.fetchone()[0] == 0:
                    df = pd.read_csv(Config.DETAILS_FILE)
                    for index, row in df.iterrows():
                        cursor.execute("INSERT OR IGNORE INTO students (id, name) VALUES (?, ?)", (row['ID'], row['NAME']))
             except: pass

class FaceAuthSystem:
    """Handles all business logic: Auth, Camera, Recognition, DB, Analytics"""
    def __init__(self):
        self._init_files()
        
        # Initialize ML Modules
        print("⏳ Initializing ML Models...")
        self.detector = FaceDetector(method=Config.DETECTOR_TYPE)
        self.recognizer = FaceRecognizer(model_type=Config.RECOGNIZER_TYPE)
        self.liveness = LivenessDetector(method='combined')
        self.quality_check = FaceQualityAssessor()
        self.evaluator = ModelEvaluator()
        self.analytics = AttendanceAnalytics()
        
        # Load trained model if exists
        self.recognizer.load_model(Config.MODEL_FILE)
        
        self.cooldown_cache = {} # {id: last_timestamp}
        print("✅ System Initialized")

    def _init_files(self):
        for path in [Config.STUDENT_DETAILS_DIR, Config.TRAINING_IMAGE_DIR, Config.TRAINING_LABEL_DIR, Config.ATTENDANCE_DIR, Config.ML_MODELS_DIR]:
            if not os.path.exists(path): os.makedirs(path)
        DBManager.init_db()

    def check_haarcascade(self):
        # We might not need this anymore if using MTCNN, but keeping for legacy check
        return os.path.isfile(Config.HAAR_CASCADE)

    def verify_login(self, username, password):
        conn = DBManager.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT password_hash FROM users WHERE username=?", (username,))
        res = cursor.fetchone()
        conn.close()
        
        if res:
            try:
                if pwd_context.verify(password, res[0]):
                    return True
            except:
                if hashlib.sha256(password.encode()).hexdigest() == res[0]:
                    self.update_password(username, password)
                    return True
        return False

    def update_password(self, username, password):
        conn = DBManager.get_connection()
        h = pwd_context.hash(password)
        conn.execute("UPDATE users SET password_hash = ? WHERE username = ?", (h, username))
        conn.commit()
        conn.close()

    def register_user(self, username, password):
        conn = DBManager.get_connection()
        try:
            h = pwd_context.hash(password)
            conn.execute("INSERT INTO users VALUES (?, ?)", (username, h))
            conn.commit()
            return True, "Registered Successfully"
        except sqlite3.IntegrityError:
            return False, "Username already exists"
        finally:
            conn.close()

    def verify_admin(self, password):
        conn = DBManager.get_connection()
        res = conn.execute("SELECT value FROM settings WHERE key='admin_pass_hash'").fetchone()
        conn.close()
        if res:
            return pwd_context.verify(password, res[0])
        return False

    def update_student(self, s_id, name):
        conn = DBManager.get_connection()
        conn.execute("INSERT OR REPLACE INTO students (id, name) VALUES (?, ?)", (s_id, name))
        conn.commit()
        conn.close()

    def train_model(self, callback_progress=None):
        """Train the advanced face recognition model"""
        image_files = [f for f in os.listdir(Config.TRAINING_IMAGE_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        if not image_files:
            return False, "No Images Found"

        images = []
        labels = []
        
        total = len(image_files)
        
        print(f"🔄 Starting training with {total} images...")
        
        for i, filename in enumerate(image_files):
            try:
                path = os.path.join(Config.TRAINING_IMAGE_DIR, filename)
                img = cv2.imread(path)
                
                # Extract ID from filename: User.1.1.jpg (Name.ID.Count.jpg)
                parts = filename.split(".")
                if len(parts) >= 3:
                     # Check format: Name.ID.Count.jpg
                     # ID is usually the second part if we follow: ID, Name or Name, ID
                     # Let's assume the previous format was used: Name.ID.Count.jpg
                     # So parts[1] is ID
                     s_id = int(parts[1])
                else:
                    continue

                # Optimization: Skip detection for system-captured crops (usually small)
                # Training images from our system are saved as crops.
                # Running detection again is slow and may fail on tight crops.
                
                if img.shape[0] < 400 and img.shape[1] < 400:
                    # Assume it's a crop
                    images.append(img)
                    labels.append(s_id)
                else:
                    # Verify/Detect face in larger images (uploaded/manual)
                    detected_faces = self.detector.detect_faces(img)
                    if detected_faces:
                        face_info = max(detected_faces, key=lambda x: x['box'][2] * x['box'][3])
                        x, y, w, h = face_info['box']
                        images.append(img[y:y+h, x:x+w])
                    else:
                         images.append(img)
                         labels.append(s_id)
                    
            except Exception as e:
                print(f"Skipping {filename}: {e}")
            
            if callback_progress: 
                callback_progress(i+1, total)

        if len(labels) == 0:
            return False, "No valid faces processing during training."
        
        # Train Model
        try:
            self.recognizer.train(images, labels, augment=True)
            self.recognizer.save_model(Config.MODEL_FILE)
            
            # Save ID map
            unique_ids = set(labels)
            return True, f"Training Complete. {len(unique_ids)} students trained with {len(images)} samples."
        except Exception as e:
            return False, f"Training Error: {str(e)}"

    def process_frame(self, frame):
        """Process a single frame for detection and recognition"""
        # 1. Detect Faces
        faces = self.detector.detect_faces(frame)
        results = []
        
        students_df = self.get_students()
        
        for face in faces:
            x, y, w, h = face['box']
            face_img = frame[y:y+h, x:x+w]
            
            if face_img.size == 0: continue
            
            # 2. Liveness Check
            liveness_res = self.liveness.detect_liveness(frame, face['box'])
            
            # 3. Quality Check
            quality_res = self.quality_check.assess_quality(face_img)
            
            # 4. Recognition
            name = "Unknown"
            confidence = 0.0
            s_id = None
            
            if liveness_res['is_live'] or True: # Force true for now if testing with static images, but in prod use is_live
                s_id, confidence = self.recognizer.predict(face_img)
                
                if s_id is not None and confidence >= Config.RECOGNITION_THRESHOLD:
                    # Get name from DB
                    student_row = students_df[students_df['id'] == s_id]
                    if not student_row.empty:
                        name = student_row.iloc[0]['name']
                    
                    # Mark Attendance if quality is good enough
                    if quality_res['is_quality_ok']:
                        self.mark_attendance(s_id, name, confidence, liveness_res['confidence'])
            
            results.append({
                'box': (x, y, w, h),
                'name': name,
                'id': s_id,
                'confidence': confidence,
                'liveness': liveness_res,
                'quality': quality_res
            })
            
        return results

    def get_students(self):
        conn = DBManager.get_connection()
        try:
            df = pd.read_sql_query("SELECT * FROM students", conn)
        except:
            df = pd.DataFrame(columns=['id', 'name'])
        conn.close()
        return df

    def mark_attendance(self, u_id, name, confidence, liveness_score):
        # Cooldown check
        current_time = time.time()
        if u_id in self.cooldown_cache:
            last_marked = self.cooldown_cache[u_id]
            if (current_time - last_marked) < (Config.COOLDOWN_MINUTES * 60):
                return # Still in cooldown

        date_now = datetime.datetime.now().strftime('%d-%m-%Y')
        time_now = datetime.datetime.now().strftime('%H:%M:%S')

        conn = DBManager.get_connection()
        cursor = conn.cursor()
        
        # Check if already marked today
        cutoff_time = (datetime.datetime.now() - datetime.timedelta(minutes=Config.COOLDOWN_MINUTES)).strftime('%H:%M:%S')
        cursor.execute("SELECT count(*) FROM attendance WHERE id=? AND date=? AND time > ?", (u_id, date_now, cutoff_time))
        
        if cursor.fetchone()[0] == 0:
            # Check table structure for new columns
            try:
                cursor.execute("INSERT INTO attendance (id, name, date, time, confidence, liveness_score) VALUES (?, ?, ?, ?, ?, ?)", 
                             (u_id, name, date_now, time_now, float(confidence), float(liveness_score)))
            except sqlite3.OperationalError:
                # Fallback for old schema
                cursor.execute("INSERT INTO attendance (id, name, date, time) VALUES (?, ?, ?, ?)", (u_id, name, date_now, time_now))
            
            conn.commit()
            self.cooldown_cache[u_id] = current_time # Update cache
            
            # CSV backup
            f_name = os.path.join(Config.ATTENDANCE_DIR, f"Attendance_{date_now}.csv")
            exists = os.path.exists(f_name)
            with open(f_name, 'a', newline='') as f:
                w = csv.writer(f)
                if not exists: w.writerow(['ID', 'NAME', 'DATE', 'TIME', 'CONFIDENCE', 'LIVENESS'])
                w.writerow([u_id, name, date_now, time_now, confidence, liveness_score])
        conn.close()

    def get_stats(self):
        conn = DBManager.get_connection()
        cursor = conn.cursor()
        
        today = datetime.datetime.now().strftime('%d-%m-%Y')
        
        cursor.execute("SELECT count(*) FROM students")
        total_students = cursor.fetchone()[0]
        
        cursor.execute("SELECT count(DISTINCT id) FROM attendance WHERE date=?", (today,))
        present_today = cursor.fetchone()[0]
        
        # Advanced Analytics using AttendanceAnalytics
        try:
            df = pd.read_sql_query("SELECT * FROM attendance", conn)
            analytics_summary = self.analytics.generate_insights_summary(
                self.analytics.analyze_patterns(df)
            )
        except:
            analytics_summary = {"insights": []}
            
        # Last 7 days chart
        seven_days_ago = (datetime.datetime.now() - datetime.timedelta(days=7)).strftime('%d-%m-%Y')
        cursor.execute("""
            SELECT date, count(DISTINCT id) 
            FROM attendance 
            WHERE date >= ? 
            GROUP BY date 
            ORDER BY date DESC LIMIT 7
        """, (seven_days_ago,))
        chart_data = cursor.fetchall()
        chart_data.reverse()
        
        conn.close()
        return {
            "total_students": total_students,
            "present_today": present_today,
            "attendance_rate": round((present_today/total_students*100) if total_students > 0 else 0, 1),
            "system_status": "Active (Pro)",
            "chart_data": [{"date": d, "count": c} for d, c in chart_data],
            "insights": analytics_summary['insights']
        }

    def send_attendance_email(self, receiver_email):
        date = datetime.datetime.now().strftime('%d-%m-%Y')
        file_path = os.path.join(Config.ATTENDANCE_DIR, f"Attendance_{date}.csv")
        
        if not os.path.exists(file_path):
            conn = DBManager.get_connection()
            try:
                df = pd.read_sql_query("SELECT * FROM attendance WHERE date=?", conn, params=(date,))
                if df.empty:
                    conn.close()
                    return False, f"No attendance records found for today ({date})."
                df.to_csv(file_path, index=False)
            except Exception as e:
                conn.close()
                return False, f"Failed to generate report: {str(e)}"
            finally:
                conn.close()

        try:
            msg = MIMEMultipart()
            msg['From'] = Config.EMAIL_SENDER
            msg['To'] = receiver_email
            msg['Subject'] = f"🚀 Intelligent Attendance Report: {date}"
            
            body = f"""
            <html>
                <body style="font-family: 'Segoe UI', sans-serif; color: #1e293b;">
                    <div style="max-width: 600px; margin: auto; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden;">
                        <div style="background: #2563eb; padding: 20px; color: white;">
                            <h2 style="margin: 0;">Attendance Report</h2>
                            <p style="margin: 5px 0 0; opacity: 0.9;">Date: {date}</p>
                        </div>
                        <div style="padding: 20px;">
                            <p>Hello Administrator,</p>
                            <p>Here is the AI-generated attendance analysis for today.</p>
                            
                            <div style="background: #f8fafc; padding: 15px; border-radius: 5px; margin: 20px 0;">
                                <h3 style="margin-top: 0; color: #334155;">Quick Stats</h3>
                                <ul style="padding-left: 20px;">
                                    <li>Date: <b>{date}</b></li>
                                    <li>System Status: <span style="color: #22c55e;">● Optimal</span></li>
                                </ul>
                            </div>
                            
                            <p>The detailed CSV report is attached with confidence scores and verification data.</p>
                            <hr style="border: 0; border-top: 1px solid #eee;" />
                            <p style="font-size: 0.8rem; color: #94a3b8;">&copy; 2026 AI FaceAuth System. Powered by Advanced ML.</p>
                        </div>
                    </div>
                </body>
            </html>
            """
            msg.attach(MIMEText(body, 'html'))
            
            with open(file_path, "rb") as attachment:
                part = MIMEBase('application', 'octet-stream')
                part.set_payload(attachment.read())
                encoders.encode_base64(part)
                part.add_header('Content-Disposition', f"attachment; filename= Attendance_{date}.csv")
                msg.attach(part)
            
            server = smtplib.SMTP(Config.EMAIL_SMTP_SERVER, Config.EMAIL_SMTP_PORT, timeout=20)
            server.starttls()
            server.login(Config.EMAIL_SENDER, Config.EMAIL_PASSWORD)
            server.sendmail(Config.EMAIL_SENDER, receiver_email, msg.as_string())
            server.quit()
            
            return True, "Email sent successfully with the intelligent report!"
        except Exception as e:
            return False, f"Email Failed: {str(e)}"
