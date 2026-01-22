import tkinter as tk
from tkinter import ttk
from tkinter import messagebox as mess
from tkinter import simpledialog as tsd
import cv2, os
import numpy as np
from PIL import Image, ImageTk
import pandas as pd
import datetime
import time
import pickle
from core import Config, DBManager, FaceAuthSystem # Import Core Logic

try:
    import face_recognition
except ImportError:
    face_recognition = None

# ==================== UI LAYER (FRONTEND) ====================
class AttendanceUI:
    def __init__(self, root):
        self.system = FaceAuthSystem() # Link to logic
        self.root = root
        self.root.title("Face Recognition Attendance System")
        self.root.geometry("1280x720")
        self.root.configure(bg=Config.BG_COLOR)
        
        self.username_var = tk.StringVar()
        self.password_var = tk.StringVar()
        
        # Cam vars
        self.cam = None
        self.is_running = False
        self.mode = None # 'capture' or 'track'
        self.capture_count = 0
        self.current_user_data = {} # {id, name}
        
        self.show_login_screen()

    def clear_window(self):
        for w in self.root.winfo_children(): w.destroy()

    def create_button(self, parent, text, cmd, bg):
        return tk.Button(parent, text=text, command=cmd, bg=bg, fg="white" if bg != Config.TEXT_COLOR else "black",
                         font=Config.FONT_BOLD, relief="flat", padx=20, pady=10, borderwidth=0)

    # --- SCREENS ---
    def show_login_screen(self):
        self.clear_window()
        f = tk.Frame(self.root, bg=Config.PANEL_COLOR, padx=40, pady=40)
        f.place(relx=0.5, rely=0.5, anchor="center")
        
        tk.Label(f, text="Login", bg=Config.PANEL_COLOR, fg=Config.TEXT_COLOR, font=Config.FONT_HEADER).pack(pady=(0,20))
        tk.Label(f, text="Username", bg=Config.PANEL_COLOR, fg=Config.TEXT_COLOR).pack(anchor="w")
        tk.Entry(f, textvariable=self.username_var, font=Config.FONT_BODY).pack(pady=(0,10))
        tk.Label(f, text="Password", bg=Config.PANEL_COLOR, fg=Config.TEXT_COLOR).pack(anchor="w")
        tk.Entry(f, textvariable=self.password_var, show="*", font=Config.FONT_BODY).pack(pady=(0,20))
        
        b_f = tk.Frame(f, bg=Config.PANEL_COLOR)
        b_f.pack()
        self.create_button(b_f, "Login", self.login, Config.ACCENT_COLOR).pack(side="left", padx=5)
        self.create_button(b_f, "Sign Up", self.show_signup, Config.TEXT_COLOR).pack(side="left", padx=5)

    def show_signup(self):
        self.clear_window()
        f = tk.Frame(self.root, bg=Config.PANEL_COLOR, padx=40, pady=40)
        f.place(relx=0.5, rely=0.5, anchor="center")
        
        tk.Label(f, text="Register", bg=Config.PANEL_COLOR, fg=Config.TEXT_COLOR, font=Config.FONT_HEADER).pack(pady=(0,20))
        tk.Entry(f, textvariable=self.username_var, font=Config.FONT_BODY).pack(pady=10)
        tk.Entry(f, textvariable=self.password_var, show="*", font=Config.FONT_BODY).pack(pady=10)
        
        b_f = tk.Frame(f, bg=Config.PANEL_COLOR)
        b_f.pack()
        self.create_button(b_f, "Register", self.register, Config.SUCCESS_COLOR).pack(side="left", padx=5)
        self.create_button(b_f, "Back", self.show_login_screen, Config.TEXT_COLOR).pack(side="left", padx=5)

    def show_dashboard(self):
        self.clear_window()
        # Top Bar
        top = tk.Frame(self.root, bg=Config.PANEL_COLOR, height=80)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="Attendance System", bg=Config.PANEL_COLOR, fg=Config.ACCENT_COLOR, font=Config.FONT_HEADER).pack(side="left", padx=20)
        self.clock_lbl = tk.Label(top, text="", bg=Config.PANEL_COLOR, fg=Config.TEXT_COLOR, font=Config.FONT_SUBHEADER)
        self.clock_lbl.pack(side="right", padx=20)
        self.update_clock()
        
        # Content
        content = tk.Frame(self.root, bg=Config.BG_COLOR)
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Left (Registration)
        left = tk.Frame(content, bg=Config.PANEL_COLOR, width=350)
        left.pack(side="left", fill="y", padx=(0,20))
        left.pack_propagate(False)
        
        tk.Label(left, text="New Student", bg=Config.PANEL_COLOR, fg=Config.TEXT_COLOR, font=Config.FONT_SUBHEADER).pack(pady=20)
        tk.Label(left, text="ID", bg=Config.PANEL_COLOR, fg=Config.TEXT_COLOR).pack(anchor="w", padx=20)
        self.txt_id = tk.Entry(left, font=Config.FONT_BODY)
        self.txt_id.pack(fill="x", padx=20)
        tk.Label(left, text="Name", bg=Config.PANEL_COLOR, fg=Config.TEXT_COLOR).pack(anchor="w", padx=20)
        self.txt_name = tk.Entry(left, font=Config.FONT_BODY)
        self.txt_name.pack(fill="x", padx=20, pady=(0,20))
        
        self.create_button(left, "Capture Images", self.start_capture, Config.ACCENT_COLOR).pack(fill="x", padx=20, pady=5)
        self.create_button(left, "Train Model", self.start_training, Config.SUCCESS_COLOR).pack(fill="x", padx=20, pady=5)
        
        self.status = tk.Label(left, text="Ready", bg=Config.PANEL_COLOR, fg=Config.ACCENT_COLOR, wraplength=300)
        self.status.pack(pady=10)
        self.progress = ttk.Progressbar(left, orient="horizontal", mode="determinate")
        self.progress.pack(fill="x", padx=20)

        # Right (Camera + Table)
        right = tk.Frame(content, bg=Config.BG_COLOR)
        right.pack(side="right", fill="both", expand=True)
        
        self.cam_label = tk.Label(right, bg="black", text="Camera Feed")
        self.cam_label.pack(fill="both", expand=True, pady=(0,10))
        
        table_f = tk.Frame(right, bg=Config.PANEL_COLOR, height=200)
        table_f.pack(fill="x", pady=(0,10))
        
        cols = ('ID', 'Name', 'Date', 'Time')
        self.tv = ttk.Treeview(table_f, columns=cols, show='headings', height=5)
        for c in cols: self.tv.heading(c, text=c); self.tv.column(c, width=100)
        self.tv.pack(fill="both", expand=True)
        
        actions = tk.Frame(right, bg=Config.BG_COLOR)
        actions.pack(fill="x")
        self.create_button(actions, "Start Attendance", self.start_tracking, Config.ACCENT_COLOR).pack(side="left", padx=5)
        self.create_button(actions, "Stop Camera", self.stop_camera, Config.ERROR_COLOR).pack(side="left", padx=5)
        self.create_button(actions, "Email Report", self.email_report, Config.ACCENT_COLOR).pack(side="left", padx=5)
        self.create_button(actions, "Logout", self.show_login_screen, Config.ERROR_COLOR).pack(side="right")

    # --- ACTIONS ---
    def email_report(self):
        receiver = tsd.askstring("Email", "Enter Receiver Email:")
        if not receiver: return
        
        # Check if sender credentials are set (simple check)
        if "your_email" in Config.EMAIL_SENDER:
             mess.showwarning("Config Required", "Please configure Sender Email & App Password in the code first.")
             return

        self.status.config(text="Sending Email...")
        self.root.update()
        
        success, msg = self.system.send_attendance_email(receiver)
        
        if success:
            mess.showinfo("Success", msg)
            self.status.config(text="Email Sent")
        else:
            mess.showerror("Error", msg)
            self.status.config(text="Email Failed")

    def update_clock(self):
        if hasattr(self, 'clock_lbl'): 
            self.clock_lbl.config(text=time.strftime("%H:%M:%S"))
            self.root.after(1000, self.update_clock)

    def login(self):
        if self.system.verify_login(self.username_var.get(), self.password_var.get()):
            self.show_dashboard()
        else:
            mess.showerror("Error", "Invalid Login")

    def register(self):
        if not self.username_var.get() or not self.password_var.get():
            mess.showerror("Error", "Fill all fields")
            return
        success, msg = self.system.register_user(self.username_var.get(), self.password_var.get())
        if success: 
            mess.showinfo("Success", msg)
            self.show_login_screen()
        else:
            mess.showerror("Error", msg)

    def start_training(self):
        pw = tsd.askstring("Admin", "Admin Password:", show="*")
        if not pw or not self.system.verify_admin(pw):
            mess.showerror("Error", "Invalid Password")
            return
            
        self.status.config(text="Training...")
        self.root.update()
        
        def update_prog(curr, total):
            self.progress['value'] = (curr/total)*100
            self.status.config(text=f"Processing: {curr}/{total}")
            self.root.update()

        success, msg = self.system.train_model(update_prog)
        self.status.config(text=msg)
        mess.showinfo("Result", msg)

    # --- CAMERA LOGIC (UI SIDE) ---
    def start_capture(self):
        if not self.system.check_haarcascade():
            mess.showerror("Error", "Haar Cascade missing")
            return
            
        sid = self.txt_id.get()
        name = self.txt_name.get()
        if not sid or not name:
             mess.showwarning("Missing Data", "Enter ID and Name")
             return
        
        self.current_user_data = {'id': sid, 'name': name}
        self.capture_count = 0
        self.mode = 'capture'
        self.status.config(text="Starting Capture...")
        
        self.stop_camera() # Reset if running
        self.cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.detector = cv2.CascadeClassifier(Config.HAAR_CASCADE)
        self.is_running = True
        self.loop()

    def start_tracking(self):
        trainer_path = os.path.join(Config.TRAINING_LABEL_DIR, "Trainner.yml")
        if not os.path.exists(trainer_path):
            mess.showerror("Error", "Train model first")
            return
            
        self.student_df = self.system.get_students()
        self.student_df.columns = self.student_df.columns.str.upper()
        
        self.mode = 'track'
        self.status.config(text="Tracking Faces...")
        
        self.stop_camera()
        self.cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.is_running = True
        self.loop()

    def stop_camera(self):
        self.is_running = False
        if self.cam: self.cam.release()
        self.cam_label.config(image='')

    def loop(self):
        if not self.is_running: return
        ret, frame = self.cam.read()
        if ret:
            processed_frame = frame
            
            if self.mode == 'capture':
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.detector.detectMultiScale(gray, 1.3, 5)
                for (x,y,w,h) in faces:
                    cv2.rectangle(processed_frame, (x,y), (x+w,y+h), (255,0,0), 2)
                    self.capture_count += 1
                    cv2.imwrite(f"{Config.TRAINING_IMAGE_DIR}/{self.current_user_data['name']}.{self.current_user_data['id']}.{self.capture_count}.jpg", gray[y:y+h,x:x+w])
                    self.status.config(text=f"Captured {self.capture_count}/60")
                    self.progress['value'] = (self.capture_count/60)*100
                    
                if self.capture_count >= 60:
                    self.stop_camera()
                    self.system.update_student(self.current_user_data['id'], self.current_user_data['name'])
                    mess.showinfo("Done", "Capture Complete")
                    return

            elif self.mode == 'track':
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.detector.detectMultiScale(gray, 1.3, 5)
                
                for (x,y,w,h) in faces:
                    cv2.rectangle(processed_frame, (x,y), (x+w,y+h), (0,255,0), 2)
                    id, conf = self.system.predict_face(gray[y:y+h,x:x+w])
                    
                    if conf < 60:
                        try:
                            rows = self.student_df.loc[self.student_df['ID'] == id]['NAME'].values
                            name = rows[0]
                            ts = time.time()
                            dt = datetime.datetime.fromtimestamp(ts).strftime('%d-%m-%Y')
                            tm = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
                            self.system.mark_attendance(id, name, dt, tm)
                            self._update_table(id, name, dt, tm)
                        except: name = "Unknown"
                    else:
                        name = "Unknown"
                        
                    cv2.putText(processed_frame, name, (x,y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

            # Display
            img = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            img.thumbnail((600, 500))
            imgtk = ImageTk.PhotoImage(image=img)
            self.cam_label.imgtk = imgtk
            self.cam_label.config(image=imgtk)

        self.root.after(30, self.loop)

    def _update_table(self, uid, name, dt, tm):
        # Avoid duplicate visual entry
        for child in self.tv.get_children():
            v = self.tv.item(child)['values']
            if str(v[0]) == str(uid) and v[2] == dt: return
        self.tv.insert('', 0, values=(uid, name, dt, tm))

if __name__ == "__main__":
    root = tk.Tk()
    app = AttendanceUI(root)
    root.mainloop()
```
