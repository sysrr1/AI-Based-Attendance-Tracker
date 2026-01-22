"""
Face Quality Assessment Module
Evaluates face image quality before recognition
"""

import cv2
import numpy as np
from typing import Tuple, Dict
import math

class FaceQualityAssessor:
    """Assess face image quality for recognition"""
    
    def __init__(self, 
                 min_face_size=50,
                 max_blur_variance=30,
                 min_brightness=40,
                 max_brightness=220,
                 max_pitch=30,
                 max_yaw=30,
                 max_roll=30):
        """
        Initialize quality assessor
        
        Args:
            min_face_size: Minimum face dimension in pixels
            max_blur_variance: Maximum Laplacian variance for blur
            min_brightness: Minimum average brightness
            max_brightness: Maximum average brightness
            max_pitch/yaw/roll: Maximum head rotation angles
        """
        self.min_face_size = min_face_size
        self.max_blur_variance = max_blur_variance
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.max_pitch = max_pitch
        self.max_yaw = max_yaw
        self.max_roll = max_roll
        
        # Load eye cascade for eye detection
        try:
            eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
            self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        except:
            self.eye_cascade = None
    
    def assess_quality(self, face_img: np.ndarray, face_box: list = None) -> Dict:
        """
        Comprehensive quality assessment
        
        Args:
            face_img: Face image (cropped or full frame)
            face_box: [x, y, w, h] if full frame
            
        Returns:
            Dictionary with quality metrics and overall score
        """
        results = {
            'is_quality_ok': True,
            'overall_score': 100.0,
            'issues': [],
            'metrics': {}
        }
        
        # 1. Size check
        size_score, size_ok = self._check_size(face_img, face_box)
        results['metrics']['size_score'] = size_score
        if not size_ok:
            results['is_quality_ok'] = False
            results['issues'].append('Face too small')
        
        # 2. Blur detection
        blur_score, blur_ok = self._check_blur(face_img)
        results['metrics']['blur_score'] = blur_score
        results['metrics']['blur_variance'] = blur_score
        if not blur_ok:
            results['is_quality_ok'] = False
            results['issues'].append('Image too blurry')
        
        # 3. Brightness check
        brightness_score, brightness_ok, avg_brightness = self._check_brightness(face_img)
        results['metrics']['brightness_score'] = brightness_score
        results['metrics']['avg_brightness'] = avg_brightness
        if not brightness_ok:
            results['is_quality_ok'] = False
            if avg_brightness < self.min_brightness:
                results['issues'].append('Too dark')
            else:
                results['issues'].append('Too bright')
        
        # 4. Contrast check
        contrast_score, contrast_ok = self._check_contrast(face_img)
        results['metrics']['contrast_score'] = contrast_score
        if not contrast_ok:
            results['is_quality_ok'] = False
            results['issues'].append('Low contrast')
        
        # 5. Eye detection (proxy for face orientation)
        eyes_detected = self._detect_eyes(face_img)
        results['metrics']['eyes_detected'] = eyes_detected
        if not eyes_detected:
            results['issues'].append('Eyes not clearly visible')
        
        # 6. Pose estimation (if landmarks available)
        # This is simplified - would need facial landmarks for accurate pose
        
        # Calculate overall score (weighted average)
        weights = {
            'size': 0.15,
            'blur': 0.30,
            'brightness': 0.25,
            'contrast': 0.20,
            'eyes': 0.10
        }
        
        overall_score = (
            weights['size'] * size_score +
            weights['blur'] * min(blur_score / self.max_blur_variance * 100, 100) +
            weights['brightness'] * brightness_score +
            weights['contrast'] * contrast_score +
            weights['eyes'] * (100 if eyes_detected else 0)
        )
        
        results['overall_score'] = round(overall_score, 2)
        
        # Quality grade
        if overall_score >= 90:
            results['grade'] = 'Excellent'
        elif overall_score >= 75:
            results['grade'] = 'Good'
        elif overall_score >= 60:
            results['grade'] = 'Fair'
        else:
            results['grade'] = 'Poor'
            results['is_quality_ok'] = False
        
        return results
    
    def _check_size(self, face_img: np.ndarray, face_box: list = None) -> Tuple[float, bool]:
        """Check if face is large enough"""
        if face_box:
            w, h = face_box[2], face_box[3]
        else:
            h, w = face_img.shape[:2]
        
        min_dim = min(w, h)
        
        if min_dim >= self.min_face_size * 1.5:
            score = 100
        elif min_dim >= self.min_face_size:
            score = 80
        else:
            score = max(0, (min_dim / self.min_face_size) * 60)
        
        is_ok = min_dim >= self.min_face_size
        return score, is_ok
    
    def _check_blur(self, face_img: np.ndarray) -> Tuple[float, bool]:
        """Detect blur using Laplacian variance"""
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
        
        # Calculate Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()
        
        # Higher variance = sharper image
        is_ok = variance >= self.max_blur_variance
        
        return variance, is_ok
    
    def _check_brightness(self, face_img: np.ndarray) -> Tuple[float, bool, float]:
        """Check brightness levels"""
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
        
        avg_brightness = np.mean(gray)
        
        # Optimal brightness range
        if self.min_brightness <= avg_brightness <= self.max_brightness:
            # Calculate how close to ideal (127.5)
            deviation = abs(avg_brightness - 127.5)
            score = max(0, 100 - (deviation / 127.5 * 100))
            is_ok = True
        else:
            is_ok = False
            if avg_brightness < self.min_brightness:
                score = (avg_brightness / self.min_brightness) * 50
            else:
                score = max(0, 100 - ((avg_brightness - self.max_brightness) / 35 * 50))
        
        return score, is_ok, avg_brightness
    
    def _check_contrast(self, face_img: np.ndarray) -> Tuple[float, bool]:
        """Check image contrast"""
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
        
        # Calculate standard deviation as contrast measure
        contrast = np.std(gray)
        
        # Good contrast is typically > 30
        if contrast >= 50:
            score = 100
        elif contrast >= 30:
            score = 80
        else:
            score = (contrast / 30) * 60
        
        is_ok = contrast >= 30
        return score, is_ok
    
    def _detect_eyes(self, face_img: np.ndarray) -> bool:
        """Detect if eyes are visible (proxy for good face orientation)"""
        if self.eye_cascade is None:
            return True  # Skip if cascade not available
        
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
        
        eyes = self.eye_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(20, 20)
        )
        
        # Should detect at least 2 eyes (sometimes detects more if eyebrows included)
        return len(eyes) >= 2
    
    def visualize_quality(self, face_img: np.ndarray, quality_results: Dict) -> np.ndarray:
        """Add quality information overlay on image"""
        output = face_img.copy()
        h, w = output.shape[:2]
        
        # Add semi-transparent overlay
        overlay = output.copy()
        
        # Color based on quality
        if quality_results['is_quality_ok']:
            color = (0, 255, 0)  # Green
        else:
            color = (0, 0, 255)  # Red
        
        # Add quality score text
        score_text = f"Quality: {quality_results['overall_score']:.1f}% ({quality_results['grade']})"
        cv2.putText(output, score_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Add issues if any
        y_offset = 60
        for issue in quality_results['issues']:
            cv2.putText(output, f"⚠ {issue}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            y_offset += 25
        
        return output
