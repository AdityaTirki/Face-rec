import customtkinter as ctk
from PIL import Image, ImageTk
import cv2
import os
import sys
import time
from deepface import DeepFace

# --- Setup Paths ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.extractor import FeatureExtractor
from utils.reid_engine import ReIDEngine

ctk.set_appearance_mode("Dark")

class RegisterApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("ADMIN: Face Registration")
        self.geometry("1000x600")

        # Load Backend
        self.db_path = os.path.join(os.path.dirname(__file__), '..', 'data')
        self.extractor = FeatureExtractor(model_name='VGG-Face')
        self.reid = ReIDEngine(embedding_dim=2622, db_path=self.db_path)

        # UI Layout
        self.grid_columnconfigure(0, weight=3) # Video
        self.grid_columnconfigure(1, weight=1) # Controls
        self.grid_rowconfigure(0, weight=1)

        # Video Area
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.video_label = ctk.CTkLabel(self.video_frame, text="Camera OFF")
        self.video_label.pack(expand=True, fill="both")

        # Controls Area
        self.controls = ctk.CTkFrame(self)
        self.controls.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)

        ctk.CTkLabel(self.controls, text="Registration Panel", font=("Arial", 20, "bold")).pack(pady=20)

        self.btn_start = ctk.CTkButton(self.controls, text="Start Camera", command=self.start_camera, fg_color="green")
        self.btn_start.pack(pady=10, fill="x", padx=20)

        self.name_entry = ctk.CTkEntry(self.controls, placeholder_text="Enter Name Here")
        self.name_entry.pack(pady=20, fill="x", padx=20)

        self.btn_capture = ctk.CTkButton(self.controls, text="💾 Capture & Save", command=self.save_face, state="disabled", fg_color="blue")
        self.btn_capture.pack(pady=10, fill="x", padx=20)

        self.lbl_status = ctk.CTkLabel(self.controls, text="Status: Ready", text_color="gray")
        self.lbl_status.pack(pady=20)

        # Variables
        self.cap = None
        self.is_running = False
        self.current_embedding = None

    def start_camera(self):
        if self.is_running: return
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.is_running = True
        self.btn_capture.configure(state="normal")
        self.update_frame()

    def update_frame(self):
        if not self.is_running: return
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()
            self.current_embedding = None # Reset

            try:
                # Detect Face
                faces = DeepFace.extract_faces(frame, detector_backend='ssd', enforce_detection=False, align=True)
                for face in faces:
                    if face['confidence'] > 0.5:
                        x, y, w, h = face['facial_area']['x'], face['facial_area']['y'], face['facial_area']['w'], face['facial_area']['h']
                        
                        # Draw Box (Blue for "Ready to Register")
                        cv2.rectangle(display_frame, (x,y), (x+w,y+h), (255, 0, 0), 2)
                        cv2.putText(display_frame, "TARGET", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

                        # Extract Embedding for saving
                        face_img = frame[y:y+h, x:x+w]
                        self.current_embedding = self.extractor.get_embedding(face_img)
                        break # Only focus on one face for registration
            except: pass

            # Update GUI
            img = Image.fromarray(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
            img = img.resize((640, 480), Image.Resampling.LANCZOS)
            imgtk = ImageTk.PhotoImage(img)
            self.video_label.configure(image=imgtk, text="")
            self.video_label.image = imgtk
        
        self.after(10, self.update_frame)

    def save_face(self):
        name = self.name_entry.get()
        if not name:
            self.lbl_status.configure(text="❌ Error: Enter a name!", text_color="red")
            return
        
        if self.current_embedding is None:
            self.lbl_status.configure(text="❌ Error: No face detected!", text_color="red")
            return

        # Register
        self.reid.register_person(self.current_embedding, name)
        self.lbl_status.configure(text=f"✅ Saved: {name}", text_color="green")
        self.name_entry.delete(0, 'end')

if __name__ == "__main__":
    app = RegisterApp()
    app.mainloop()