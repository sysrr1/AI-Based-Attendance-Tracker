"""
Advanced Face Detection Module
Supports multiple state-of-the-art detectors:
- MTCNN (Multi-task Cascaded CNN)
- RetinaFace
- MediaPipe
- Haar Cascade (fallback)
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import time

class FaceDetector:
    """Unified interface for multiple face detection methods"""
    
    def __init__(self, method='mtcnn', min_confidence=0.9):
        """
        Initialize face detector
        
        Args:
            method: 'mtcnn', 'mediapipe', 'haar', 'retina'
            min_confidence: Minimum detection confidence (0-1)
        """
        self.method = method
        self.min_confidence = min_confidence
        self.detector = None
        self._init_detector()
        
    def _init_detector(self):
        """Initialize the selected detector"""
        try:
            if self.method == 'mtcnn':
                from mtcnn import MTCNN
                self.detector = MTCNN(min_face_size=20)
                print("✅ MTCNN detector initialized")
                
            elif self.method == 'mediapipe':
                import mediapipe as mp
                try:
                    # Explicit import for Windows compatibility
                    from mediapipe.python.solutions import face_detection
                    self.mp_face_detection = face_detection
                except ImportError:
                    self.mp_face_detection = mp.solutions.face_detection
                
                self.detector = self.mp_face_detection.FaceDetection(
                    model_selection=1,  # 0 for short range, 1 for full range
                    min_detection_confidence=self.min_confidence
                )
                print("✅ MediaPipe detector initialized")
                
            elif self.method == 'haar':
                haar_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                self.detector = cv2.CascadeClassifier(haar_path)
                print("✅ Haar Cascade detector initialized")
                
            elif self.method == 'retina':
                # RetinaFace implementation (requires insightface)
                try:
                    from insightface.app import FaceAnalysis
                    self.detector = FaceAnalysis(providers=['CPUExecutionProvider'])
                    self.detector.prepare(ctx_id=0, det_size=(640, 640))
                    print("✅ RetinaFace detector initialized")
                except:
                    print("⚠️ RetinaFace not available, falling back to MTCNN")
                    self.method = 'mtcnn'
                    self._init_detector()
                    
        except Exception as e:
            print(f"❌ Error initializing {self.method}: {e}")
            print("⚠️ Falling back to Haar Cascade")
            self.method = 'haar'
            haar_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.detector = cv2.CascadeClassifier(haar_path)
    
    def detect_faces(self, image: np.ndarray) -> List[dict]:
        """
        Detect faces in image
        
        Args:
            image: Input image (BGR or RGB)
            
        Returns:
            List of face dictionaries with keys: 'box', 'confidence', 'landmarks'
        """
        start_time = time.time()
        
        if self.method == 'mtcnn':
            faces = self._detect_mtcnn(image)
        elif self.method == 'mediapipe':
            faces = self._detect_mediapipe(image)
        elif self.method == 'haar':
            faces = self._detect_haar(image)
        elif self.method == 'retina':
            faces = self._detect_retina(image)
        else:
            faces = []
        
        detection_time = (time.time() - start_time) * 1000  # ms
        
        # Add detection time to each face
        for face in faces:
            face['detection_time_ms'] = detection_time / len(faces) if faces else detection_time
            
        return faces
    
    def _detect_mtcnn(self, image: np.ndarray) -> List[dict]:
        """MTCNN detection"""
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = image
            
        detections = self.detector.detect_faces(rgb_image)
        
        faces = []
        for det in detections:
            if det['confidence'] >= self.min_confidence:
                box = det['box']  # [x, y, w, h]
                faces.append({
                    'box': box,
                    'confidence': det['confidence'],
                    'landmarks': det.get('keypoints', {}),
                    'method': 'mtcnn'
                })
        return faces
    
    def _detect_mediapipe(self, image: np.ndarray) -> List[dict]:
        """MediaPipe detection"""
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb_image)
        
        faces = []
        if results.detections:
            h, w = image.shape[:2]
            for detection in results.detections:
                if detection.score[0] >= self.min_confidence:
                    bbox = detection.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    width = int(bbox.width * w)
                    height = int(bbox.height * h)
                    
                    faces.append({
                        'box': [x, y, width, height],
                        'confidence': detection.score[0],
                        'landmarks': {},
                        'method': 'mediapipe'
                    })
        return faces
    
    def _detect_haar(self, image: np.ndarray) -> List[dict]:
        """Haar Cascade detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        detections = self.detector.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        faces = []
        for (x, y, w, h) in detections:
            faces.append({
                'box': [x, y, w, h],
                'confidence': 0.95,  # Haar doesn't provide confidence
                'landmarks': {},
                'method': 'haar'
            })
        return faces
    
    def _detect_retina(self, image: np.ndarray) -> List[dict]:
        """RetinaFace detection"""
        detections = self.detector.get(image)
        
        faces = []
        for det in detections:
            bbox = det.bbox.astype(int)  # [x1, y1, x2, y2]
            x, y = bbox[0], bbox[1]
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            
            faces.append({
                'box': [x, y, w, h],
                'confidence': det.det_score,
                'landmarks': {
                    'left_eye': tuple(det.kps[0]),
                    'right_eye': tuple(det.kps[1]),
                    'nose': tuple(det.kps[2]),
                    'left_mouth': tuple(det.kps[3]),
                    'right_mouth': tuple(det.kps[4])
                },
                'method': 'retina'
            })
        return faces
    
    def draw_faces(self, image: np.ndarray, faces: List[dict]) -> np.ndarray:
        """Draw bounding boxes and landmarks on image"""
        output = image.copy()
        
        for face in faces:
            x, y, w, h = face['box']
            conf = face['confidence']
            
            # Draw bounding box
            color = (0, 255, 0) if conf >= 0.95 else (0, 255, 255)
            cv2.rectangle(output, (x, y), (x+w, y+h), color, 2)
            
            # Draw confidence
            text = f"{face['method']}: {conf:.2f}"
            cv2.putText(output, text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw landmarks if available
            landmarks = face.get('landmarks', {})
            for landmark_name, (lx, ly) in landmarks.items():
                cv2.circle(output, (int(lx), int(ly)), 2, (255, 0, 0), -1)
                
        return output
