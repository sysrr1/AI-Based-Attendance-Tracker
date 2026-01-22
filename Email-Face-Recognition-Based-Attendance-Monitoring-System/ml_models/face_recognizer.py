"""
Advanced Face Recognition Module
Supports multiple state-of-the-art models:
- FaceNet (128D embeddings)
- LBPH (OpenCV - lightweight)
- face_recognition library (dlib)
"""

import cv2
import numpy as np
import pickle
import os
from typing import Tuple, List, Dict, Optional
import time
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

class FaceRecognizer:
    """Unified interface for multiple face recognition models"""
    
    def __init__(self, model_type='facenet', distance_metric='cosine'):
        """
        Initialize face recognizer
        
        Args:
            model_type: 'facenet', 'lbph', 'face_recognition'
            distance_metric: 'cosine', 'euclidean'
        """
        self.model_type = model_type
        self.distance_metric = distance_metric
        self.model = None
        self.encodings_db = {}  # {id: [list of embeddings]}
        self.id_to_name = {}
        
        self._init_model()
        
    def _init_model(self):
        """Initialize the selected model"""
        try:
            if self.model_type == 'facenet':
                # Try FaceNet with facenet-pytorch
                try:
                    from facenet_pytorch import InceptionResnetV1, MTCNN
                    self.model = InceptionResnetV1(pretrained='vggface2').eval()
                    print("✅ FaceNet (facenet-pytorch) initialized")
                except ImportError:
                    print("⚠️ facenet-pytorch not available")
                    # Fallback to face_recognition
                    self.model_type = 'face_recognition'
                    self._init_model()
                    
            elif self.model_type == 'face_recognition':
                # Using face_recognition library (dlib-based)
                try:
                    import face_recognition
                    self.model = face_recognition
                    print("✅ face_recognition (dlib) initialized")
                except ImportError:
                    print("⚠️ face_recognition not available, falling back to LBPH")
                    self.model_type = 'lbph'
                    self._init_model()
                    
            elif self.model_type == 'lbph':
                # OpenCV LBPH (lightweight, works offline)
                self.model = cv2.face.LBPHFaceRecognizer_create()
                print("✅ LBPH initialized")
                
        except Exception as e:
            print(f"❌ Error initializing {self.model_type}: {e}")
            print("⚠️ Falling back to LBPH")
            self.model_type = 'lbph'
            self.model = cv2.face.LBPHFaceRecognizer_create()
    
    def extract_embedding(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract face embedding/encoding
        
        Args:
            face_img: Face image (aligned and cropped)
            
        Returns:
            Embedding vector or None
        """
        try:
            if self.model_type == 'facenet':
                # Resize to 160x160 for FaceNet
                import torch
                from torchvision import transforms
                
                face_resized = cv2.resize(face_img, (160, 160))
                face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                
                # Normalize and transform
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
                ])
                
                face_tensor = transform(face_rgb).unsqueeze(0)
                
                with torch.no_grad():
                    embedding = self.model(face_tensor).numpy()[0]
                
                return embedding
                
            elif self.model_type == 'face_recognition':
                # face_recognition library
                face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                encodings = self.model.face_encodings(face_rgb)
                
                if len(encodings) > 0:
                    return encodings[0]
                return None
                
            elif self.model_type == 'lbph':
                # LBPH doesn't use embeddings, just return grayscale
                gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
                return cv2.resize(gray, (100, 100))
                
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            return None
    
    def train(self, face_images: List[np.ndarray], labels: List[int], augment=True):
        """
        Train the model on face images
        
        Args:
            face_images: List of face images
            labels: List of corresponding person IDs
            augment: Whether to augment training data
        """
        print(f"🚀 Training {self.model_type} model...")
        start_time = time.time()
        
        if self.model_type == 'lbph':
            # LBPH training
            gray_images = []
            for img in face_images:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
                gray_images.append(gray)
            
            if augment:
                # Augment data
                aug_images, aug_labels = self._augment_data(gray_images, labels)
                self.model.train(aug_images, np.array(aug_labels))
            else:
                self.model.train(gray_images, np.array(labels))
            
        else:
            # Embedding-based models (FaceNet, face_recognition)
            self.encodings_db = {}
            
            for img, label in zip(face_images, labels):
                embedding = self.extract_embedding(img)
                
                if embedding is not None:
                    if label not in self.encodings_db:
                        self.encodings_db[label] = []
                    self.encodings_db[label].append(embedding)
            
            # Optionally normalize embeddings
            if self.distance_metric == 'cosine':
                for label in self.encodings_db:
                    self.encodings_db[label] = [
                        normalize(emb.reshape(1, -1))[0] 
                        for emb in self.encodings_db[label]
                    ]
        
        training_time = time.time() - start_time
        unique_persons = len(set(labels))
        print(f"✅ Training complete: {unique_persons} persons, {len(labels)} samples in {training_time:.2f}s")
    
    def _augment_data(self, images: List[np.ndarray], labels: List[int]) -> Tuple[List, List]:
        """Augment training data"""
        augmented_images = list(images)
        augmented_labels = list(labels)
        
        for img, label in zip(images, labels):
            # Random brightness
            bright = cv2.convertScaleAbs(img, alpha=1.2, beta=10)
            augmented_images.append(bright)
            augmented_labels.append(label)
            
            # Random rotation
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), 5, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h))
            augmented_images.append(rotated)
            augmented_labels.append(label)
        
        return augmented_images, augmented_labels
    
    def predict(self, face_img: np.ndarray, threshold: float = 0.6) -> Tuple[Optional[int], float]:
        """
        Predict person ID from face image
        
        Args:
            face_img: Face image
            threshold: Confidence threshold (0-1)
            
        Returns:
            (person_id, confidence) or (None, 0)
        """
        if self.model_type == 'lbph':
            gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
            
            try:
                label, confidence = self.model.predict(gray)
                # LBPH: lower confidence = better match
                # Convert to 0-1 scale (inverse)
                normalized_conf = max(0, min(1, 1 - (confidence / 100)))
                
                if normalized_conf >= threshold:
                    return label, normalized_conf
                return None, normalized_conf
            except:
                return None, 0.0
                
        else:
            # Embedding-based recognition
            embedding = self.extract_embedding(face_img)
            
            if embedding is None or not self.encodings_db:
                return None, 0.0
            
            # Find best match
            best_match_id = None
            best_confidence = 0.0
            
            for person_id, person_embeddings in self.encodings_db.items():
                for stored_embedding in person_embeddings:
                    if self.distance_metric == 'cosine':
                        # Cosine similarity
                        similarity = cosine_similarity(
                            embedding.reshape(1, -1),
                            stored_embedding.reshape(1, -1)
                        )[0][0]
                        confidence = (similarity + 1) / 2  # Convert from [-1, 1] to [0, 1]
                    else:
                        # Euclidean distance
                        distance = np.linalg.norm(embedding - stored_embedding)
                        confidence = max(0, 1 - (distance / 2))  # Normalize
                    
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_match_id = person_id
            
            if best_confidence >= threshold:
                return best_match_id, best_confidence
            return None, best_confidence
    
    def save_model(self, filepath: str):
        """Save trained model"""
        if self.model_type == 'lbph':
            self.model.save(filepath)
        else:
            # Save encodings database
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'encodings_db': self.encodings_db,
                    'id_to_name': self.id_to_name,
                    'model_type': self.model_type,
                    'distance_metric': self.distance_metric
                }, f)
    
    def load_model(self, filepath: str):
        """Load trained model"""
        if not os.path.exists(filepath):
            print(f"⚠️ Model file not found: {filepath}")
            return False
        
        try:
            if self.model_type == 'lbph':
                self.model.read(filepath)
            else:
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                    self.encodings_db = data.get('encodings_db', {})
                    self.id_to_name = data.get('id_to_name', {})
                    self.model_type = data.get('model_type', self.model_type)
                    self.distance_metric = data.get('distance_metric', self.distance_metric)
            
            print(f"✅ Model loaded from {filepath}")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        if self.model_type == 'lbph':
            return {
                'model_type': 'LBPH',
                'num_persons': 0,  # LBPH doesn't expose this easily
                'embedding_dim': None
            }
        else:
            num_persons = len(self.encodings_db)
            total_embeddings = sum(len(embs) for embs in self.encodings_db.values())
            embedding_dim = len(list(self.encodings_db.values())[0][0]) if self.encodings_db else 0
            
            return {
                'model_type': self.model_type,
                'num_persons': num_persons,
                'total_embeddings': total_embeddings,
                'embedding_dim': embedding_dim,
                'distance_metric': self.distance_metric
            }
