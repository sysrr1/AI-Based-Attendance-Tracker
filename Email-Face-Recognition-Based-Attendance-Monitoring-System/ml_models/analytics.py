"""
Advanced Analytics & Insights Module
Predictive analytics, anomaly detection, and pattern recognition
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class AttendanceAnalytics:
    """Advanced analytics for attendance data"""
    
    def __init__(self):
        """Initialize analytics engine"""
        self.scaler = StandardScaler()
        self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
        
    def predict_attendance(self, historical_data: pd.DataFrame, days_ahead: int = 7) -> Dict:
        """
        Predict future attendance using time series analysis
        
        Args:
            historical_data: DataFrame with columns: date, student_count
            days_ahead: Number of days to forecast
            
        Returns:
            Dictionary with predictions
        """
        try:
            from prophet import Prophet
            
            # Prepare data for Prophet
            df = historical_data[['date', 'student_count']].copy()
            df.columns = ['ds', 'y']
            df['ds'] = pd.to_datetime(df['ds'])
            
            # Train model
            model = Prophet(
                yearly_seasonality=False,
                weekly_seasonality=True,
                daily_seasonality=False
            )
            model.fit(df)
            
            # Make predictions
            future = model.make_future_dataframe(periods=days_ahead)
            forecast = model.predict(future)
            
            # Extract predictions
            predictions = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(days_ahead)
            
            return {
                'predictions': predictions.to_dict('records'),
                'model_used': 'Prophet',
                'confidence': 'high'
            }
            
        except ImportError:
            # Fallback to simple moving average
            return self._simple_forecast(historical_data, days_ahead)
    
    def _simple_forecast(self, historical_data: pd.DataFrame, days_ahead: int) -> Dict:
        """Simple moving average forecast"""
        recent_avg = historical_data['student_count'].tail(7).mean()
        recent_std = historical_data['student_count'].tail(7).std()
        
        predictions = []
        for i in range(days_ahead):
            pred_date = pd.Timestamp.now() + pd.Timedelta(days=i+1)
            predictions.append({
                'ds': pred_date,
                'yhat': recent_avg,
                'yhat_lower': recent_avg - recent_std,
                'yhat_upper': recent_avg + recent_std
            })
        
        return {
            'predictions': predictions,
            'model_used': 'Moving Average',
            'confidence': 'medium'
        }
    
    def cluster_students(self, attendance_data: pd.DataFrame, n_clusters: int = 3) -> Dict:
        """
        Cluster students by attendance patterns
        
        Args:
            attendance_data: DataFrame with student_id and attendance metrics
            n_clusters: Number of clusters (e.g., High/Medium/Low)
            
        Returns:
            Dictionary with cluster assignments
        """
        # Extract features for clustering
        features = ['attendance_rate', 'avg_confidence', 'late_arrivals', 'early_departures']
        X = attendance_data[features].values
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Perform clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        # Assign cluster labels
        attendance_data['cluster'] = clusters
        
        # Interpret clusters
        cluster_stats = {}
        for i in range(n_clusters):
            cluster_data = attendance_data[attendance_data['cluster'] == i]
            cluster_stats[f'Cluster_{i}'] = {
                'count': len(cluster_data),
                'avg_attendance_rate': cluster_data['attendance_rate'].mean(),
                'avg_confidence': cluster_data['avg_confidence'].mean(),
                'characteristics': self._interpret_cluster(cluster_data, attendance_data)
            }
        
        return {
            'clusters': attendance_data[['student_id', 'cluster']].to_dict('records'),
            'cluster_stats': cluster_stats,
            'n_clusters': n_clusters
        }
    
    def _interpret_cluster(self, cluster_data: pd.DataFrame, all_data: pd.DataFrame) -> str:
        """Interpret cluster characteristics"""
        avg_rate = cluster_data['attendance_rate'].mean()
        overall_avg = all_data['attendance_rate'].mean()
        
        if avg_rate > overall_avg + 10:
            return "High Performers"
        elif avg_rate < overall_avg - 10:
            return "At-Risk Students"
        else:
            return "Average Performers"
    
    def detect_anomalies(self, attendance_data: pd.DataFrame) -> Dict:
        """
        Detect anomalous attendance patterns
        
        Args:
            attendance_data: DataFrame with attendance records
            
        Returns:
            Dictionary with anomalies
        """
        # Features for anomaly detection
        features = ['attendance_rate', 'avg_confidence', 'consecutive_absences', 'late_arrivals']
        X = attendance_data[features].values
        
        # Fit anomaly detector
        anomalies = self.anomaly_detector.fit_predict(X)
        
        # Extract anomalous records
        attendance_data['is_anomaly'] = anomalies == -1
        anomalous_students = attendance_data[attendance_data['is_anomaly']]
        
        return {
            'anomalies_detected': len(anomalous_students),
            'anomalous_students': anomalous_students[['student_id', 'student_name', 'attendance_rate']].to_dict('records'),
            'percentage': f"{(len(anomalous_students) / len(attendance_data) * 100):.1f}%"
        }
    
    def analyze_patterns(self, attendance_logs: pd.DataFrame) -> Dict:
        """
        Analyze attendance patterns and trends
        
        Args:
            attendance_logs: DataFrame with date, time, student_id
            
        Returns:
            Dictionary with pattern analysis
        """
        insights = {}
        
        # Day of week analysis
        attendance_logs['day_of_week'] = pd.to_datetime(attendance_logs['date']).dt.day_name()
        day_stats = attendance_logs.groupby('day_of_week').size()
        insights['busiest_day'] = day_stats.idxmax()
        insights['slowest_day'] = day_stats.idxmin()
        insights['day_distribution'] = day_stats.to_dict()
        
        # Time of day analysis
        attendance_logs['hour'] = pd.to_datetime(attendance_logs['time'], format='%H:%M:%S').dt.hour
        hour_stats = attendance_logs.groupby('hour').size()
        insights['peak_hour'] = int(hour_stats.idxmax())
        insights['hour_distribution'] = hour_stats.to_dict()
        
        # Trend analysis
        attendance_logs['date_dt'] = pd.to_datetime(attendance_logs['date'])
        daily_counts = attendance_logs.groupby('date_dt').size()
        
        if len(daily_counts) > 7:
            recent_avg = daily_counts.tail(7).mean()
            previous_avg = daily_counts.head(-7).tail(7).mean() if len(daily_counts) > 14 else recent_avg
            
            trend = 'increasing' if recent_avg > previous_avg else 'decreasing'
            change_pct = ((recent_avg - previous_avg) / previous_avg * 100) if previous_avg > 0 else 0
            
            insights['trend'] = {
                'direction': trend,
                'change_percentage': round(change_pct, 2),
                'recent_avg': round(recent_avg, 2),
                'previous_avg': round(previous_avg, 2)
            }
        
        return insights
    
    def identify_at_risk_students(self, attendance_data: pd.DataFrame, threshold: float = 75.0) -> List[Dict]:
        """
        Identify students at risk of poor attendance
        
        Args:
            attendance_data: DataFrame with student attendance metrics
            threshold: Attendance rate threshold (%)
            
        Returns:
            List of at-risk students
        """
        at_risk = attendance_data[attendance_data['attendance_rate'] < threshold].copy()
        at_risk = at_risk.sort_values('attendance_rate')
        
        at_risk_list = []
        for _, student in at_risk.iterrows():
            risk_level = 'Critical' if student['attendance_rate'] < 60 else 'Warning'
            
            at_risk_list.append({
                'student_id': student['student_id'],
                'student_name': student.get('student_name', 'Unknown'),
                'attendance_rate': round(student['attendance_rate'], 2),
                'risk_level': risk_level,
                'recommendations': self._generate_recommendations(student)
            })
        
        return at_risk_list
    
    def _generate_recommendations(self, student_data: pd.Series) -> List[str]:
        """Generate recommendations for at-risk students"""
        recommendations = []
        
        if student_data['attendance_rate'] < 50:
            recommendations.append("Immediate intervention required")
            recommendations.append("Contact student and parents")
        elif student_data['attendance_rate'] < 75:
            recommendations.append("Monitor closely")
            recommendations.append("Send attendance warning")
        
        if student_data.get('consecutive_absences', 0) > 3:
            recommendations.append("Check for extended absence reason")
        
        return recommendations
    
    def calculate_student_metrics(self, attendance_logs: pd.DataFrame, student_id: int) -> Dict:
        """
        Calculate comprehensive metrics for a single student
        
        Args:
            attendance_logs: All attendance records
            student_id: Student ID to analyze
            
        Returns:
            Dictionary with student metrics
        """
        student_logs = attendance_logs[attendance_logs['id'] == student_id].copy()
        
        if len(student_logs) == 0:
            return {'error': 'No attendance records found'}
        
        # Calculate metrics
        total_days = (pd.to_datetime(student_logs['date'].max()) - 
                     pd.to_datetime(student_logs['date'].min())).days + 1
        attendance_days = len(student_logs)
        attendance_rate = (attendance_days / total_days * 100) if total_days > 0 else 0
        
        # Time analysis
        student_logs['time_dt'] = pd.to_datetime(student_logs['time'], format='%H:%M:%S')
        avg_arrival_time = student_logs['time_dt'].mean()
        
        # Streak analysis
        student_logs['date_dt'] = pd.to_datetime(student_logs['date'])
        student_logs = student_logs.sort_values('date_dt')
        
        current_streak = 0
        max_streak = 0
        temp_streak = 1
        
        for i in range(1, len(student_logs)):
            if (student_logs.iloc[i]['date_dt'] - student_logs.iloc[i-1]['date_dt']).days == 1:
                temp_streak += 1
            else:
                max_streak = max(max_streak, temp_streak)
                temp_streak = 1
        
        max_streak = max(max_streak, temp_streak)
        current_streak = temp_streak
        
        return {
            'student_id': student_id,
            'total_days_enrolled': total_days,
            'days_attended': attendance_days,
            'attendance_rate': round(attendance_rate, 2),
            'avg_arrival_time': avg_arrival_time.strftime('%H:%M:%S'),
            'current_streak': current_streak,
            'max_streak': max_streak,
            'last_attendance': student_logs['date'].max()
        }
    
    def generate_insights_summary(self, all_data: Dict) -> Dict:
        """Generate comprehensive insights summary"""
        summary = {
            'generated_at': pd.Timestamp.now().isoformat(),
            'insights': []
        }
        
        # Add various insights
        if 'trend' in all_data:
            trend = all_data['trend']
            summary['insights'].append(f"Attendance is {trend['direction']} by {abs(trend['change_percentage']):.1f}%")
        
        if 'at_risk_count' in all_data:
            summary['insights'].append(f"{all_data['at_risk_count']} students identified as at-risk")
        
        if 'anomalies' in all_data:
            summary['insights'].append(f"{all_data['anomalies']} anomalous patterns detected")
        
        return summary
