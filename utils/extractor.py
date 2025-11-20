from deepface import DeepFace
import numpy as np

class FeatureExtractor:
    # Changed default to 'ArcFace' (Best for masks/occlusion)
    def __init__(self, model_name='ArcFace'):
        self.model_name = model_name
        print(f"Initializing {model_name}...")
        try:
            # Warmup run
            DeepFace.represent(
                img_path=np.zeros((100,100,3), dtype=np.uint8), 
                model_name=self.model_name, 
                enforce_detection=False
            )
        except Exception as e:
            print(f"Warning during model warmup: {e}")

    def get_embedding(self, face_image):
        try:
            embeddings = DeepFace.represent(
                img_path=face_image, 
                model_name=self.model_name,
                enforce_detection=False
            )
            if embeddings:
                return np.array(embeddings[0]['embedding'], dtype=np.float32)
        except Exception as e:
            return None
        return None