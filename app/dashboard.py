import os
# Optimized settings
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import streamlit as st
import cv2
import numpy as np
import sys
import time
from deepface import DeepFace

# --- Setup Paths ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.extractor import FeatureExtractor
from utils.reid_engine import ReIDEngine

# --- Config ---
st.set_page_config(page_title="Face Re-ID System", layout="wide")

# --- Session State ---
if 'program_state' not in st.session_state: st.session_state.program_state = "LIVE"
if 'frozen_frame' not in st.session_state: st.session_state.frozen_frame = None
if 'detected_embedding' not in st.session_state: st.session_state.detected_embedding = None

# --- Load Models ---
@st.cache_resource
def load_models():
    db_path = os.path.join(os.path.dirname(__file__), '..', 'data')
    # SWITCHING TO VGG-Face (More robust than FaceNet for unaligned crops)
    extractor = FeatureExtractor(model_name='VGG-Face')
    reid_engine = ReIDEngine(embedding_dim=2622, similarity_threshold=0.6, db_path=db_path) # VGG-Face is 2622D
    return extractor, reid_engine

try:
    with st.spinner("Loading AI Models..."):
        extractor, reid_engine = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# --- Sidebar ---
st.sidebar.title("Control Panel")
run_system = st.sidebar.toggle("🔴 Start Camera System", value=False)
st.sidebar.metric("Registered Faces", reid_engine.index.ntotal)
st.sidebar.info("1. Start Camera\n2. Look for the 'TARGET' text\n3. Click Freeze")

# --- Main Layout ---
st.title("👁️ Real-Time Face Re-Identification")
video_placeholder = st.empty()

# ==========================
# MODE: REGISTRATION
# ==========================
if st.session_state.program_state == "FROZEN":
    st.warning("⏸️ Video Paused. Register the detected face.")
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.session_state.frozen_frame is not None:
            st.image(cv2.cvtColor(st.session_state.frozen_frame, cv2.COLOR_BGR2RGB))
    with col2:
        new_name = st.text_input("Enter Name:")
        c1, c2 = st.columns(2)
        if c1.button("💾 Save & Resume", type="primary"):
            if new_name and st.session_state.detected_embedding is not None:
                reid_engine.register_person(st.session_state.detected_embedding, new_name)
                st.success(f"Registered {new_name}!")
                time.sleep(1)
                st.session_state.program_state = "LIVE"
                st.session_state.frozen_frame = None
                st.rerun()
        if c2.button("❌ Cancel"):
            st.session_state.program_state = "LIVE"
            st.session_state.frozen_frame = None
            st.rerun()

# ==========================
# MODE: LIVE VIDEO
# ==========================
else:
    if run_system:
        col_btn, _ = st.columns([1, 4])
        # Only enable button, logic happens in loop
        freeze_req = col_btn.button("📸 FREEZE & REGISTER", use_container_width=True)
        if freeze_req:
            st.session_state.want_to_freeze = True

    if run_system:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened(): cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

        if not cap.isOpened():
            st.error("🚨 Could not open webcam.")
        else:
            while cap.isOpened():
                if not run_system: break
                ret, frame = cap.read()
                if not ret: break
                
                output_frame = frame.copy()
                
                # Variables to track the BEST face for registration
                largest_face_area = 0
                best_embedding = None
                
                try:
                    # 1. Detect Faces
                    face_objs = DeepFace.extract_faces(
                        img_path=frame, 
                        detector_backend='ssd', 
                        enforce_detection=False,
                        align=True
                    )
                    
                    for face in face_objs:
                        if face.get('confidence', 0) > 0.5:
                            region = face['facial_area']
                            x, y, w, h = region['x'], region['y'], region['w'], region['h']
                            area = w * h
                            
                            # Draw Detection Box for EVERYONE
                            cv2.rectangle(output_frame, (x,y), (x+w,y+h), (255, 0, 0), 2)

                            # Extract Embedding
                            face_img = frame[y:y+h, x:x+w]
                            if face_img.size > 0:
                                embedding = extractor.get_embedding(face_img)
                                
                                if embedding is not None:
                                    # Identify Person
                                    name, score = reid_engine.identify_person(embedding)
                                    
                                    # Color Logic
                                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                                    label = f"{name} ({score:.2f})"
                                    
                                    # Update Box with ID
                                    cv2.rectangle(output_frame, (x,y), (x+w,y+h), color, 2)
                                    cv2.putText(output_frame, label, (x, y-10), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                                    
                                    # CHECK IF THIS IS THE MAIN SUBJECT (Largest Face)
                                    if area > largest_face_area:
                                        largest_face_area = area
                                        best_embedding = embedding
                                        # Draw "TARGET" indicator on the main face
                                        cv2.circle(output_frame, (x + w//2, y + h//2), 5, (0, 255, 255), -1)
                                        cv2.putText(output_frame, "TARGET", (x, y + h + 20),
                                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                except Exception as e:
                    pass

                video_placeholder.image(cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB), channels="RGB")

                # Handle Freeze Request using the BEST face found
                if st.session_state.want_to_freeze:
                    if best_embedding is not None:
                        st.session_state.frozen_frame = output_frame
                        st.session_state.detected_embedding = best_embedding
                        st.session_state.program_state = "FROZEN"
                        cap.release()
                        st.rerun()
                    else:
                        # If no valid face was found in this frame
                        st.warning("⚠️ No clear face detected! Ensure the 'TARGET' text is visible.")
                        st.session_state.want_to_freeze = False

            cap.release()
    else:
        st.info("System stopped.")
        video_placeholder.image(np.zeros((480, 640, 3), dtype=np.uint8), caption="Off")