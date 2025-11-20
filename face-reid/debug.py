import cv2
import os
from deepface import DeepFace

# Force CPU settings to avoid memory crashes
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

print("\n" + "="*40)
print("   STARTING DIAGNOSTIC TEST")
print("="*40)

# 1. Test Camera
print("[1/3] Testing Camera Connection...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ ERROR: Could not open ANY camera.")
    exit()

ret, frame = cap.read()
if not ret:
    print("❌ ERROR: Camera opened, but sent no image (Black screen).")
    exit()
else:
    print("✅ Camera OK! Image captured.")

# 2. Test AI Detection (The part that is failing)
print("[2/3] Testing Face Detection (Backend: opencv)...")
try:
    # We use 'opencv' first because it has NO download requirement
    faces = DeepFace.detectFaces(
        img_path=frame, 
        detector_backend='opencv', 
        enforce_detection=False
    )
    print(f"✅ SUCCESS! DeepFace is working. Found {len(faces)} face(s).")
    
    # Print the confidence of the first face
    if len(faces) > 0:
        print(f"   -> Face Confidence: {faces[0].get('confidence', 0)}")
    else:
        print("   -> ⚠️ 0 Faces found. (Lighting issue?)")

except Exception as e:
    print("\n❌ CRITICAL ERROR IN DEEPFACE:")
    print(f"{e}")
    print("\nTIP: If the error mentions 'tf-keras', run: pip install tf-keras")

# 3. Test Feature Extraction
print("[3/3] Testing Feature Extraction (Model: FaceNet)...")
try:
    # This tests if the model weights can load
    embeddings = DeepFace.represent(
        img_path=frame,
        model_name='FaceNet',
        detector_backend='opencv',
        enforce_detection=False
    )
    print("✅ SUCCESS! FaceNet loaded and generated embeddings.")
except Exception as e:
    print(f"❌ ERROR Loading FaceNet: {e}")

cap.release()
print("="*40)
print("TEST COMPLETE")
print("="*40 + "\n")