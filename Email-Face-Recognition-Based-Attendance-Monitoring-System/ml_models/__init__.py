"""
ML Models Package
Advanced face recognition and analytics modules
"""

from .face_detector import FaceDetector
from .quality_assessment import FaceQualityAssessor
from .liveness_detection import LivenessDetector
from .face_recognizer import FaceRecognizer
from .model_evaluator import ModelEvaluator
from .analytics import AttendanceAnalytics

__all__ = [
    'FaceDetector',
    'FaceQualityAssessor',
    'LivenessDetector',
    'FaceRecognizer',
    'ModelEvaluator',
    'AttendanceAnalytics'
]

__version__ = '1.0.0'
