import customtkinter as ctk
from PIL import Image, ImageTk
import cv2
import os
import sys
import threading
import time
import shutil
import numpy as np
import pyttsx3  
import pythoncom # REQUIRED for Windows Voice in threads
from deepface import DeepFace

# --- Setup Paths ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.extractor import FeatureExtractor
from utils.reid_engine import ReIDEngine

# --- Theme Settings ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class UnifiedFaceApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # 1. Window Setup
        self.title("Face Re-ID System: Monitor & Register")
        self.geometry("1200x750") 

        # 2. Load AI Backend
        self.db_path = os.path.join(os.path.dirname(__file__), '..', 'data')
        TARGET_DIM = 512 

        try:
            self.reid = ReIDEngine(embedding_dim=TARGET_DIM, db_path=self.db_path)
        except Exception as e:
            print(f"Database Update Required ({e}). Resetting...")
            if os.path.exists(self.db_path):
                shutil.rmtree(self.db_path)
            os.makedirs(self.db_path, exist_ok=True)
            self.reid = ReIDEngine(embedding_dim=TARGET_DIM, db_path=self.db_path)

        print("Loading ArcFace Model...")
        self.extractor = FeatureExtractor(model_name='ArcFace')
        print("AI Ready!")

        # 3. Variables
        self.cap = None
        self.is_running = False
        self.target_embedding = None 
        self.tracking_name = None
        
        # Voice Config
        self.last_spoken = {} 
        self.alert_cooldown = 5   # Repeat alerts every 5 seconds
        self.welcome_cooldown = 15 # Repeat welcome only every 15 seconds

        # 4. Build GUI
        self.setup_ui()

    def setup_ui(self):
        """Creates the layout"""
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- LEFT SIDEBAR ---
        self.sidebar = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        self.logo = ctk.CTkLabel(self.sidebar, text="SECURITY PANEL", font=("Arial", 24, "bold"))
        self.logo.pack(pady=30)

        self.lbl_stats = ctk.CTkLabel(self.sidebar, text=f"Database: {self.reid.index.ntotal} People", font=("Arial", 16))
        self.lbl_stats.pack(pady=10)

        # Standard Controls
        self.btn_start = ctk.CTkButton(self.sidebar, text="▶ START SYSTEM", command=self.start_camera, fg_color="green", height=40)
        self.btn_start.pack(padx=20, pady=10, fill="x")

        self.btn_stop = ctk.CTkButton(self.sidebar, text="⏹ STOP SYSTEM", command=self.stop_camera, fg_color="red", height=40, state="disabled")
        self.btn_stop.pack(padx=20, pady=10, fill="x")

        # RE-IDENTIFICATION SECTION
        ctk.CTkLabel(self.sidebar, text="— RE_IDENTIFICATION —", text_color="gray").pack(pady=(30, 10))
        
        self.btn_track = ctk.CTkButton(self.sidebar, text="🔍 TRACK PERSON", command=self.set_tracking_target, fg_color="#5A20CB", height=40)
        self.btn_track.pack(padx=20, pady=5, fill="x")
        
        self.lbl_track_status = ctk.CTkLabel(self.sidebar, text="Not tracking anyone", text_color="gray", font=("Arial", 12))
        self.lbl_track_status.pack(padx=20, pady=5)
        
        # Voice Toggle
        self.voice_enabled = ctk.CTkSwitch(self.sidebar, text="🔊 Voice Alerts", onvalue=True, offvalue=False)
        self.voice_enabled.select() # ON by default
        self.voice_enabled.pack(padx=20, pady=10)

        # Registration Section
        ctk.CTkLabel(self.sidebar, text="— NEW PERSON —", text_color="gray").pack(pady=(30, 10))
        
        self.btn_register = ctk.CTkButton(self.sidebar, text="📸 FREEZE & REGISTER", command=self.initiate_registration, state="disabled", fg_color="#E59400", text_color="black")
        self.btn_register.pack(padx=20, pady=10, fill="x")
        
        self.lbl_info = ctk.CTkLabel(self.sidebar, text="Wait for 'TARGET' text\non face to register.", text_color="gray", font=("Arial", 12))
        self.lbl_info.pack(padx=20, pady=5)

        # --- RIGHT AREA ---
        self.video_frame = ctk.CTkFrame(self, fg_color="#1e1e1e")
        self.video_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        
        self.video_label = ctk.CTkLabel(self.video_frame, text="Camera is OFF", font=("Arial", 24))
        self.video_label.pack(expand=True, fill="both")

    # --- SPEECH ENGINE (Fixed for Windows Threads) ---
    def say_name(self, text):
        def _speak():
            try:
                # This line fixes the "Silence" bug on Windows
                pythoncom.CoInitialize() 
                
                engine = pyttsx3.init()
                engine.setProperty('rate', 170) 
                engine.say(text)
                engine.runAndWait()
                print(f"🔊 Speaking: {text}") # Debug print
            except Exception as e:
                print(f"Voice Error: {e}")

        threading.Thread(target=_speak, daemon=True).start()

    def check_and_speak(self, name, is_alert=False):
        if not self.voice_enabled.get(): return
        
        current_time = time.time()
        last_time = self.last_spoken.get(name, 0)
        
        # Use different cooldowns for Alerts vs Welcomes
        cooldown = self.alert_cooldown if is_alert else self.welcome_cooldown
        
        if current_time - last_time > cooldown:
            self.last_spoken[name] = current_time
            
            if is_alert:
                self.say_name(f"Alert! {name} detected!")
            else:
                self.say_name(f"Welcome, {name}")

    def start_camera(self):
        if self.is_running: return

        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        
        if not self.cap.isOpened():
            self.lbl_info.configure(text="Error: Camera not found", text_color="red")
            return

        self.is_running = True
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_register.configure(state="normal")
        self.video_label.configure(text="") 
        self.update_frame()

    def stop_camera(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.video_label.configure(image=None, text="Camera is OFF")
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.btn_register.configure(state="disabled")

    def update_frame(self):
        if not self.is_running: return

        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()
            
            self.target_embedding = None
            largest_face_area = 0

            try:
                faces = DeepFace.extract_faces(
                    img_path=frame, 
                    detector_backend='ssd', 
                    enforce_detection=False,
                    align=True
                )

                for face in faces:
                    if face.get('confidence', 0) > 0.3:
                        x, y, w, h = face['facial_area']['x'], face['facial_area']['y'], face['facial_area']['w'], face['facial_area']['h']
                        area = w * h
                        
                        face_img = frame[y:y+h, x:x+w]
                        embedding = self.extractor.get_embedding(face_img)
                        
                        name = "Unknown"
                        color = (0, 0, 255) # Red (Unknown)

                        if embedding is not None:
                            found_name, score = self.reid.identify_person(embedding)
                            if found_name != "Unknown":
                                name = f"{found_name} ({score:.2f})"
                                color = (0, 255, 0) # Green (Known)
                            
                            # TRACKING LOGIC
                            if self.tracking_name and self.tracking_name.lower() in found_name.lower():
                                color = (255, 0, 255) # PURPLE for Target Found
                                name = f"ALERT: {found_name}"
                                cv2.rectangle(display_frame, (x,y), (x+w,y+h), color, 4)
                                
                                # TRIGGER VOICE ALERT
                                self.check_and_speak(found_name, is_alert=True)
                            else:
                                cv2.rectangle(display_frame, (x,y), (x+w,y+h), color, 2)
                                # TRIGGER WELCOME VOICE
                                if found_name != "Unknown":
                                    self.check_and_speak(found_name, is_alert=False)

                        cv2.putText(display_frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                        if area > largest_face_area and embedding is not None:
                            largest_face_area = area
                            self.target_embedding = embedding
                            cv2.circle(display_frame, (x + w//2, y + h//2), 5, (0, 255, 255), -1)
                            cv2.putText(display_frame, "TARGET", (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            except Exception:
                pass

            img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img)
            
            win_w = self.video_frame.winfo_width()
            win_h = self.video_frame.winfo_height()
            if win_w > 10: 
                img_pil = img_pil.resize((win_w, win_h), Image.Resampling.LANCZOS)
            
            img_tk = ImageTk.PhotoImage(img_pil)
            self.video_label.configure(image=img_tk)
            self.video_label.image = img_tk

        if self.is_running:
            self.after(10, self.update_frame)

    def set_tracking_target(self):
        self.is_running = False 
        dialog = ctk.CTkInputDialog(text="Enter name to re-identify (e.g. Aditya):", title="Set Re-ID Target")
        target = dialog.get_input()
        
        if target:
            self.tracking_name = target
            self.lbl_track_status.configure(text=f"TRACKING: {target}", text_color="#AA00FF")
            print(f"Tracking set for: {target}")
        else:
            self.tracking_name = None
            self.lbl_track_status.configure(text="Not tracking anyone", text_color="gray")
            
        self.is_running = True
        self.update_frame()

    def initiate_registration(self):
        if self.target_embedding is None:
            print("No target found!")
            return
        
        self.is_running = False 
        dialog = ctk.CTkInputDialog(text="Enter Name for TARGET face:", title="New Registration")
        new_name = dialog.get_input()
        
        if new_name:
            try:
                self.reid.register_person(self.target_embedding, new_name)
                self.lbl_stats.configure(text=f"Database: {self.reid.index.ntotal} People")
                print(f"Registered {new_name}")
            except Exception as e:
                print(f"Registration Error: {e}")
        
        self.is_running = True
        self.update_frame()

if __name__ == "__main__":
    app = UnifiedFaceApp()
    app.mainloop()