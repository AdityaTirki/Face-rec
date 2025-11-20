import faiss
import numpy as np
import os
import pickle

class ReIDEngine:
    # Changed default threshold to 0.40 (Better for VGG-Face)
    def __init__(self, embedding_dim=128, similarity_threshold=0.40, db_path='data'):
        self.embedding_dim = embedding_dim
        self.similarity_threshold = similarity_threshold
        self.db_path = db_path
        self.index_file = os.path.join(self.db_path, 'faiss_index.bin')
        self.map_file = os.path.join(self.db_path, 'id_map.pkl')

        # Create data directory
        os.makedirs(self.db_path, exist_ok=True)
        
        self.load_database()

    def _normalize(self, embedding):
        if embedding is None: return None
        norm = np.linalg.norm(embedding)
        if norm == 0: return embedding
        return embedding / norm

    def load_database(self):
        """Safely loads database, checking for dimension errors"""
        try:
            if os.path.exists(self.index_file):
                self.index = faiss.read_index(self.index_file)
                
                # CRITICAL FIX: Check if loaded index matches current model
                if self.index.d != self.embedding_dim:
                    print(f"⚠️ Database dimension mismatch (Loaded: {self.index.d}, Needed: {self.embedding_dim}). Resetting DB.")
                    self.index = faiss.IndexFlatIP(self.embedding_dim)
                    self.faiss_id_to_person_id = {}
                else:
                    # Load Names
                    if os.path.exists(self.map_file):
                        with open(self.map_file, 'rb') as f:
                            self.faiss_id_to_person_id = pickle.load(f)
                    else:
                        self.faiss_id_to_person_id = {}
            else:
                self.index = faiss.IndexFlatIP(self.embedding_dim)
                self.faiss_id_to_person_id = {}

            print(f"Re-ID Engine ready. {self.index.ntotal} identities loaded.")

        except Exception as e:
            print(f"Error loading database: {e}. Creating new one.")
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.faiss_id_to_person_id = {}

    def save_database(self):
        try:
            faiss.write_index(self.index, self.index_file)
            with open(self.map_file, 'wb') as f:
                pickle.dump(self.faiss_id_to_person_id, f)
            print("Database saved successfully.")
        except Exception as e:
            print(f"Error saving database: {e}")

    def register_person(self, embedding, name):
        # Check Dimensions before crashing
        if len(embedding) != self.embedding_dim:
            print(f"❌ Error: Embedding size {len(embedding)} does not match DB size {self.embedding_dim}")
            return None

        normalized_embedding = self._normalize(embedding)
        if normalized_embedding is None: return None
            
        embedding_to_add = np.expand_dims(normalized_embedding, axis=0).astype(np.float32)

        self.index.add(embedding_to_add)
        faiss_id = self.index.ntotal - 1
        self.faiss_id_to_person_id[faiss_id] = name
        
        print(f"✅ Registered {name} (ID: {faiss_id})")
        self.save_database()
        return name

    def identify_person(self, embedding):
        normalized_embedding = self._normalize(embedding)
        if normalized_embedding is None: return "Error", 0.0

        embedding_to_search = np.expand_dims(normalized_embedding, axis=0).astype(np.float32)

        if self.index.ntotal == 0: return "Unknown", 0.0

        D, I = self.index.search(embedding_to_search, 1)
        faiss_id = I[0][0]
        similarity = D[0][0]
        
        # Debug print to see exact score
        # print(f"Score: {similarity:.2f} | ID: {faiss_id}")

        if similarity > self.similarity_threshold:
            person_id = self.faiss_id_to_person_id.get(faiss_id, "Unknown")
            return person_id, similarity
        else:
            return "Unknown", similarity