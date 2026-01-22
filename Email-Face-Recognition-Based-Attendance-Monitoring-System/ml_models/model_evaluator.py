"""
Model Evaluation & Metrics Module
Track and analyze face recognition performance
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import json
import os
from datetime import datetime

class ModelEvaluator:
    """Comprehensive model evaluation and metrics tracking"""
    
    def __init__(self, save_dir='ml_models/evaluations'):
        """Initialize evaluator"""
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        self.metrics_history = []
        self.predictions_log = []
        
    def evaluate_predictions(self, 
                           y_true: List[int], 
                           y_pred: List[int], 
                           y_conf: List[float],
                           class_names: Dict[int, str] = None) -> Dict:
        """
        Comprehensive evaluation of predictions
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_conf: Prediction confidence scores
            class_names: Mapping of label IDs to names
            
        Returns:
            Dictionary with all metrics
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_conf = np.array(y_conf)
        
        # Handle unknown predictions (None or -1)
        valid_mask = (y_pred != -1) & (y_pred is not None)
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'total_predictions': len(y_true),
            'valid_predictions': np.sum(valid_mask)
        }
        
        if np.sum(valid_mask) == 0:
            results['error'] = 'No valid predictions'
            return results
        
        # Filter to valid predictions
        y_true_valid = y_true[valid_mask]
        y_pred_valid = y_pred[valid_mask]
        y_conf_valid = y_conf[valid_mask]
        
        # Accuracy Metrics
        results['accuracy'] = float(accuracy_score(y_true_valid, y_pred_valid))
        results['precision'] = float(precision_score(y_true_valid, y_pred_valid, average='weighted', zero_division=0))
        results['recall'] = float(recall_score(y_true_valid, y_pred_valid, average='weighted', zero_division=0))
        results['f1_score'] = float(f1_score(y_true_valid, y_pred_valid, average='weighted', zero_division=0))
        
        # True/False Accept/Reject Rates
        results['tar'] = float(np.mean(y_true_valid == y_pred_valid))  # True Accept Rate
        results['far'] = float(np.mean(y_true_valid != y_pred_valid))  # False Accept Rate
        results['frr'] = 1 - results['tar']  # False Reject Rate
        
        # Confidence statistics
        results['avg_confidence'] = float(np.mean(y_conf_valid))
        results['min_confidence'] = float(np.min(y_conf_valid))
        results['max_confidence'] = float(np.max(y_conf_valid))
        results['std_confidence'] = float(np.std(y_conf_valid))
        
        # Confidence by correctness
        correct_mask = y_true_valid == y_pred_valid
        if np.sum(correct_mask) > 0:
            results['avg_confidence_correct'] = float(np.mean(y_conf_valid[correct_mask]))
        if np.sum(~correct_mask) > 0:
            results['avg_confidence_incorrect'] = float(np.mean(y_conf_valid[~correct_mask]))
        
        # Per-class metrics
        unique_classes = np.unique(np.concatenate([y_true_valid, y_pred_valid]))
        per_class_metrics = {}
        
        for cls in unique_classes:
            cls_true = y_true_valid == cls
            cls_pred = y_pred_valid == cls
            
            tp = np.sum(cls_true & cls_pred)
            fp = np.sum(~cls_true & cls_pred)
            fn = np.sum(cls_true & ~cls_pred)
            tn = np.sum(~cls_true & ~cls_pred)
            
            class_name = class_names.get(cls, f"ID_{cls}") if class_names else f"ID_{cls}"
            
            per_class_metrics[class_name] = {
                'true_positives': int(tp),
                'false_positives': int(fp),
                'false_negatives': int(fn),
                'true_negatives': int(tn),
                'precision': float(tp / (tp + fp)) if (tp + fp) > 0 else 0,
                'recall': float(tp / (tp + fn)) if (tp + fn) > 0 else 0,
                'support': int(np.sum(cls_true))
            }
        
        results['per_class_metrics'] = per_class_metrics
        
        # Confusion Matrix
        cm = confusion_matrix(y_true_valid, y_pred_valid)
        results['confusion_matrix'] = cm.tolist()
        
        # Save results
        self.metrics_history.append(results)
        self._save_metrics(results)
        
        return results
    
    def plot_confusion_matrix(self, 
                             y_true: List[int], 
                             y_pred: List[int],
                             class_names: Dict[int, str] = None,
                             save_path: str = None) -> str:
        """Generate confusion matrix plot"""
        cm = confusion_matrix(y_true, y_pred)
        
        if class_names:
            labels = [class_names.get(i, f"ID_{i}") for i in sorted(set(y_true + y_pred))]
        else:
            labels = sorted(set(y_true + y_pred))
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.save_dir, f'confusion_matrix_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_roc_curve(self, 
                       y_true: np.ndarray, 
                       y_scores: np.ndarray,
                       save_path: str = None) -> str:
        """Plot ROC curve"""
        # For multi-class, we need to binarize
        from sklearn.preprocessing import label_binarize
        unique_classes = np.unique(y_true)
        
        if len(unique_classes) > 2:
            # Multi-class ROC
            y_true_bin = label_binarize(y_true, classes=unique_classes)
            
            plt.figure(figsize=(10, 8))
            
            for i, cls in enumerate(unique_classes):
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_scores[:, i] if y_scores.ndim > 1 else y_scores)
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, label=f'Class {cls} (AUC = {roc_auc:.2f})')
        else:
            # Binary ROC
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if save_path is None:
            save_path = os.path.join(self.save_dir, f'roc_curve_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_confidence_distribution(self,
                                    y_conf_correct: List[float],
                                    y_conf_incorrect: List[float],
                                    save_path: str = None) -> str:
        """Plot confidence score distributions"""
        plt.figure(figsize=(10, 6))
        
        plt.hist(y_conf_correct, bins=20, alpha=0.5, label='Correct Predictions', color='green')
        plt.hist(y_conf_incorrect, bins=20, alpha=0.5, label='Incorrect Predictions', color='red')
        
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.title('Confidence Distribution by Correctness')
        plt.legend()
        plt.grid(alpha=0.3)
        
        if save_path is None:
            save_path = os.path.join(self.save_dir, f'confidence_dist_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def calculate_eer(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calculate Equal Error Rate (EER)"""
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        fnr = 1 - tpr
        
        # Find where FPR and FNR intersect
        eer_threshold = thresholds[np.nanargmin(np.absolute(fnr - fpr))]
        eer = fpr[np.nanargmin(np.absolute(fnr - fpr))]
        
        return float(eer)
    
    def log_prediction(self, 
                      student_id: int, 
                      student_name: str,
                      predicted_id: int, 
                      confidence: float,
                      is_correct: bool,
                      timestamp: str = None):
        """Log a single prediction for analysis"""
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        log_entry = {
            'timestamp': timestamp,
            'student_id': student_id,
            'student_name': student_name,
            'predicted_id': predicted_id,
            'confidence': confidence,
            'is_correct': is_correct
        }
        
        self.predictions_log.append(log_entry)
        
        # Save to CSV
        log_df = pd.DataFrame([log_entry])
        log_file = os.path.join(self.save_dir, 'predictions_log.csv')
        
        if os.path.exists(log_file):
            log_df.to_csv(log_file, mode='a', header=False, index=False)
        else:
            log_df.to_csv(log_file, mode='w', header=True, index=False)
    
    def get_performance_summary(self) -> Dict:
        """Get overall performance summary"""
        if not self.metrics_history:
            return {'error': 'No evaluation data available'}
        
        latest = self.metrics_history[-1]
        
        summary = {
            'latest_evaluation': latest,
            'total_evaluations': len(self.metrics_history),
            'trend': {}
        }
        
        # Calculate trends if we have multiple evaluations
        if len(self.metrics_history) > 1:
            metrics_to_track = ['accuracy', 'precision', 'recall', 'f1_score']
            
            for metric in metrics_to_track:
                values = [m.get(metric, 0) for m in self.metrics_history]
                summary['trend'][metric] = {
                    'current': values[-1],
                    'previous': values[-2],
                    'change': values[-1] - values[-2],
                    'avg': np.mean(values),
                    'std': np.std(values)
                }
        
        return summary
    
    def _save_metrics(self, metrics: Dict):
        """Save metrics to JSON file"""
        filename = f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.save_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2)
    
    def generate_report(self, save_path: str = None) -> str:
        """Generate comprehensive evaluation report"""
        if not self.metrics_history:
            return "No evaluation data available"
        
        latest = self.metrics_history[-1]
        
        report = f"""
# Face Recognition Model Evaluation Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Overall Performance

- **Accuracy**: {latest.get('accuracy', 0):.2%}
- **Precision**: {latest.get('precision', 0):.2%}
- **Recall**: {latest.get('recall', 0):.2%}
- **F1-Score**: {latest.get('f1_score', 0):.2%}

## Error Rates

- **True Accept Rate (TAR)**: {latest.get('tar', 0):.2%}
- **False Accept Rate (FAR)**: {latest.get('far', 0):.2%}
- **False Reject Rate (FRR)**: {latest.get('frr', 0):.2%}

## Confidence Statistics

- **Average Confidence**: {latest.get('avg_confidence', 0):.2%}
- **Std Dev**: {latest.get('std_confidence', 0):.3f}
- **Range**: [{latest.get('min_confidence', 0):.2%} - {latest.get('max_confidence', 0):.2%}]

## Per-Class Performance

"""
        
        per_class = latest.get('per_class_metrics', {})
        for class_name, metrics in per_class.items():
            report += f"""
### {class_name}
- Precision: {metrics['precision']:.2%}
- Recall: {metrics['recall']:.2%}
- Support: {metrics['support']} samples
"""
        
        if save_path is None:
            save_path = os.path.join(self.save_dir, f'report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.md')
        
        with open(save_path, 'w') as f:
            f.write(report)
        
        return save_path
