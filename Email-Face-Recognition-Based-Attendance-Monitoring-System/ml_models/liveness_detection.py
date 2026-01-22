"""
Liveness Detection Module
Detects if the face is from a real person or a spoof attack (photo/video)
"""

import cv2
import numpy as np
from typing import Dict, Tuple
from collections import deque
import time

class LivenessDetector:
    """Multi-method liveness detection"""
    
    def __init__(self, method='blink', history_size=30):
        """
        Initialize liveness detector
        
        Args:
            method: 'blink', 'texture', 'motion', 'combined'
            history_size: Number of frames to track
        """
        self.method = method
        self.history_size = history_size
        
        # Blink detection
        self.ear_history = deque(maxlen=history_size)
        self.blink_counter = 0
        self.total_blinks = 0
        self.blink_start_time = time.time()
        
        # Motion detection
        self.prev_frame = None
        self.motion_history = deque(maxlen=history_size)
        
        # Texture analysis
        self.texture_scores = deque(maxlen=history_size)
        
        # Eye cascade for blink detection
        try:
            eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
            self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        except:
            self.eye_cascade = None
        
        print(f"✅ Liveness detector initialized: {method}")
    
    def detect_liveness(self, frame: np.ndarray, face_box: list) -> Dict:
        """
        Perform liveness detection
        
        Args:
            frame: Full frame image
            face_box: [x, y, w, h] of detected face
            
        Returns:
            Dictionary with liveness results
        """
        results = {
            'is_live': False,
            'confidence': 0.0,
            'method': self.method,
            'details': {}
        }
        
        if self.method == 'blink':
            results = self._detect_blink(frame, face_box)
        elif self.method == 'texture':
            results = self._detect_texture(frame, face_box)
        elif self.method == 'motion':
            results = self._detect_motion(frame, face_box)
        elif self.method == 'combined':
            results = self._combined_detection(frame, face_box)
        
        return results
    
    def _detect_blink(self, frame: np.ndarray, face_box: list) -> Dict:
        """
        Blink detection using Eye Aspect Ratio (EAR)
        Real faces blink, photos don't
        """
        x, y, w, h = face_box
        face_roi = frame[y:y+h, x:x+w]
        
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
        
        # Detect eyes
        if self.eye_cascade is not None:
            eyes = self.eye_cascade.detectMultiScale(
                gray_face,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(20, 20)
            )
        else:
            eyes = []
        
        # Calculate Eye Aspect Ratio (simplified - proper EAR needs landmarks)
        # For now, we'll use eye detection confidence as proxy
        ear = len(eyes) / 2.0 if len(eyes) <= 2 else 1.0
        
        # If eyes detected, calculate simple EAR
        if len(eyes) >= 2:
            # Sort eyes by x-coordinate
            eyes = sorted(eyes, key=lambda e: e[0])
            
            # Simple EAR calculation (height/width ratio)
            left_eye = eyes[0]
            right_eye = eyes[1]
            
            left_ear = left_eye[3] / left_eye[2] if left_eye[2] > 0 else 0
            right_ear = right_eye[3] / right_eye[2] if right_eye[2] > 0 else 0
            
            ear = (left_ear + right_ear) / 2.0
        else:
            ear = 0.3  # Default if no eyes detected
        
        self.ear_history.append(ear)
        
        # Detect blink (EAR < threshold)
        EAR_THRESHOLD = 0.25
        if ear < EAR_THRESHOLD:
            self.blink_counter += 1
        else:
            if self.blink_counter >= 2:  # Blink detected
                self.total_blinks += 1
            self.blink_counter = 0
        
        # Calculate blink rate (blinks per minute)
        elapsed_time = time.time() - self.blink_start_time
        blink_rate = (self.total_blinks / max(elapsed_time, 1)) * 60
        
        # Typical human blink rate: 15-20 blinks/minute
        # We need at least 1-2 blinks in first 10 seconds
        is_live = self.total_blinks >= 1 and elapsed_time >= 3
        confidence = min(self.total_blinks * 30, 100)  # 30% per blink, max 100%
        
        return {
            'is_live': is_live,
            'confidence': confidence,
            'method': 'blink',
            'details': {
                'total_blinks': self.total_blinks,
                'blink_rate': round(blink_rate, 2),
                'current_ear': round(ear, 3),
                'eyes_detected': len(eyes)
            }
        }
    
    def _detect_texture(self, frame: np.ndarray, face_box: list) -> Dict:
        """
        Texture analysis to detect printed photos
        Photos have different frequency patterns (Moiré patterns, print artifacts)
        """
        x, y, w, h = face_box
        face_roi = frame[y:y+h, x:x+w]
        
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
        
        # Apply FFT to detect print patterns
        f_transform = np.fft.fft2(gray_face)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
        
        # High frequency components indicate real skin texture
        # Low frequency indicates smooth printed surface
        high_freq_energy = np.mean(magnitude_spectrum[int(h*0.4):int(h*0.6), int(w*0.4):int(w*0.6)])
        
        # LBP (Local Binary Patterns) for texture
        lbp = self._calculate_lbp(gray_face)
        lbp_variance = np.var(lbp)
        
        # Real skin has higher texture variance
        texture_score = min((lbp_variance / 1000) * 100, 100)
        self.texture_scores.append(texture_score)
        
        avg_texture_score = np.mean(self.texture_scores) if self.texture_scores else 0
        
        # Thresholds (tuned empirically)
        is_live = avg_texture_score > 40  # Real skin typically > 40
        confidence = min(avg_texture_score, 100)
        
        return {
            'is_live': is_live,
            'confidence': confidence,
            'method': 'texture',
            'details': {
                'texture_score': round(texture_score, 2),
                'lbp_variance': round(lbp_variance, 2),
                'high_freq_energy': round(high_freq_energy, 2)
            }
        }
    
    def _calculate_lbp(self, image: np.ndarray, radius=1, neighbors=8) -> np.ndarray:
        """Calculate Local Binary Pattern"""
        rows, cols = image.shape
        lbp = np.zeros_like(image)
        
        for i in range(radius, rows - radius):
            for j in range(radius, cols - radius):
                center = image[i, j]
                binary_string = ''
                
                for n in range(neighbors):
                    angle = 2 * np.pi * n / neighbors
                    x = i + int(radius * np.cos(angle))
                    y = j + int(radius * np.sin(angle))
                    
                    if 0 <= x < rows and 0 <= y < cols:
                        binary_string += '1' if image[x, y] >= center else '0'
                
                lbp[i, j] = int(binary_string, 2) if binary_string else 0
        
        return lbp
    
    def _detect_motion(self, frame: np.ndarray, face_box: list) -> Dict:
        """
        Motion detection - real faces have subtle movements
        Photos/videos have different motion patterns
        """
        x, y, w, h = face_box
        face_roi = frame[y:y+h, x:x+w]
        
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
        
        if self.prev_frame is not None and self.prev_frame.shape == gray_face.shape:
            # Calculate optical flow (motion)
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_frame, gray_face, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            
            # Calculate motion magnitude
            magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
            avg_motion = np.mean(magnitude)
            
            self.motion_history.append(avg_motion)
            
            # Real faces have subtle but consistent motion
            # Photos have no motion, videos have unnatural motion
            if len(self.motion_history) >= 10:
                motion_variance = np.var(self.motion_history)
                avg_motion_score = np.mean(self.motion_history)
                
                # Real face: some motion (0.5-3.0), with variance
                is_live = (0.5 < avg_motion_score < 5.0) and (motion_variance > 0.1)
                confidence = min((motion_variance * 50), 100)
            else:
                is_live = False
                confidence = 0
                motion_variance = 0
        else:
            avg_motion = 0
            motion_variance = 0
            is_live = False
            confidence = 0
        
        self.prev_frame = gray_face.copy()
        
        return {
            'is_live': is_live,
            'confidence': confidence,
            'method': 'motion',
            'details': {
                'avg_motion': round(avg_motion, 3),
                'motion_variance': round(motion_variance, 3) if motion_variance else 0,
                'frames_analyzed': len(self.motion_history)
            }
        }
    
    def _combined_detection(self, frame: np.ndarray, face_box: list) -> Dict:
        """Combine multiple liveness methods for robust detection"""
        blink_result = self._detect_blink(frame, face_box)
        texture_result = self._detect_texture(frame, face_box)
        motion_result = self._detect_motion(frame, face_box)
        
        # Weighted voting
        weights = {'blink': 0.4, 'texture': 0.35, 'motion': 0.25}
        
        combined_confidence = (
            weights['blink'] * blink_result['confidence'] +
            weights['texture'] * texture_result['confidence'] +
            weights['motion'] * motion_result['confidence']
        )
        
        # Need at least 2 methods to agree for high confidence
        votes = sum([
            blink_result['is_live'],
            texture_result['is_live'],
            motion_result['is_live']
        ])
        
        is_live = votes >= 2 and combined_confidence >= 60
        
        return {
            'is_live': is_live,
            'confidence': round(combined_confidence, 2),
            'method': 'combined',
            'details': {
                'blink': blink_result,
                'texture': texture_result,
                'motion': motion_result,
                'votes': votes
            }
        }
    
    def reset(self):
        """Reset detector state"""
        self.ear_history.clear()
        self.blink_counter = 0
        self.total_blinks = 0
        self.blink_start_time = time.time()
        self.prev_frame = None
        self.motion_history.clear()
        self.texture_scores.clear()
