"""
Extinction prediction module.
Predicts discharge arc extinction timing using intensity trends and anomaly detection.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from scipy import stats
import config


class ExtinctionPredictor:
    """Predicts arc extinction timing based on discharge characteristics."""

    @staticmethod
    def detect_extinction_approach(features: Dict) -> Tuple[bool, float]:
        """
        Detect if discharge is approaching extinction using intensity decay rate.
        
        Args:
            features: Dict from FeatureExtractor.extract_trajectory_features()
            
        Returns:
            Tuple of (is_approaching_extinction, confidence_score 0-1)
        """
        intensity = features['intensity_smooth']
        intensity_grad = features['intensity_gradient']
        
        # Calculate decay rate in last half of sequence
        valid_grads = intensity_grad[~np.isnan(intensity_grad)]
        if len(valid_grads) < 5:
            return False, 0.0
        
        # Average gradient in recent frames
        decay_rate = np.mean(valid_grads[-10:])
        
        # Threshold for extinction approach
        is_approaching = decay_rate < -config.EXTINCTION_INTENSITY_DECAY_THRESHOLD
        
        # Confidence based on consistency of decay
        decay_consistency = -decay_rate / (np.std(valid_grads) + 1e-6)
        confidence = min(1.0, max(0.0, decay_consistency / 3.0))  # Normalize to 0-1
        
        return is_approaching, confidence

    @staticmethod
    def fit_extinction_trend(intensity: np.ndarray, window_size: Optional[int] = None) -> Tuple[float, float, float]:
        """
        Fit linear trend to intensity to predict extinction.
        
        Args:
            intensity: Array of peak intensity values
            window_size: Number of frames to use for fitting (from end); 
                        defaults to config.EXTINCTION_TREND_WINDOW
            
        Returns:
            Tuple of (slope, intercept, r_squared)
        """
        if window_size is None:
            window_size = config.EXTINCTION_TREND_WINDOW
        
        # Use last N frames with valid intensity data
        valid_mask = intensity > 0
        valid_indices = np.where(valid_mask)[0]
        
        if len(valid_indices) < 2:
            return 0.0, 0.0, 0.0
        
        # Take last window_size frames
        use_indices = valid_indices[-window_size:]
        if len(use_indices) < 2:
            use_indices = valid_indices
        
        x_data = use_indices.astype(float)
        y_data = intensity[use_indices].astype(float)
        
        # Linear fit
        slope, intercept, r_value, p_value, std_err = stats.linregress(x_data, y_data)
        r_squared = r_value ** 2
        
        return slope, intercept, r_squared

    @staticmethod
    def predict_extinction_frame(intensity: np.ndarray, frames: np.ndarray) -> Tuple[Optional[int], float]:
        """
        Predict frame number at which intensity reaches zero (extinction).
        
        Args:
            intensity: Array of peak intensity values
            frames: Array of frame indices
            
        Returns:
            Tuple of (predicted_frame_index, confidence_score_0_to_1)
        """
        # Get last valid intensity point
        valid_mask = intensity > 0
        valid_indices = np.where(valid_mask)[0]
        
        if len(valid_indices) < 2:
            return None, 0.0
        
        # Fit trend
        slope, intercept, r_squared = ExtinctionPredictor.fit_extinction_trend(intensity)
        
        # Check if trend is meaningful
        if r_squared < config.MIN_R_SQUARED_THRESHOLD:
            return None, 0.0
        
        # Check if slope is negative (intensity decreasing)
        if slope >= 0:
            return None, 0.0
        
        # Calculate when intensity reaches zero: slope * frame + intercept = 0
        # frame = -intercept / slope
        if slope == 0:
            return None, 0.0
        
        predicted_frame = -intercept / slope
        
        # Check if prediction is within reasonable future range
        last_valid_frame = frames[valid_indices[-1]]
        frames_ahead = predicted_frame - last_valid_frame
        
        if frames_ahead < 0 or frames_ahead > config.MAX_PREDICTION_FRAMES:
            return None, 0.0
        
        # Confidence based on R² and slope consistency
        confidence = r_squared
        
        return int(predicted_frame), confidence

    @staticmethod
    def calculate_extinction_metrics(features: Dict, phase_result: Dict) -> Dict:
        """
        Calculate comprehensive extinction metrics.
        
        Args:
            features: Dict from FeatureExtractor.extract_trajectory_features()
            phase_result: Dict from PhaseClassifier.classify_discharge_phases()
            
        Returns:
            Dictionary with extinction prediction results
        """
        intensity = features['intensity_smooth']
        frames = features['frames']
        
        # Detect if approaching extinction
        is_approaching, approach_confidence = ExtinctionPredictor.detect_extinction_approach(features)
        
        # Predict extinction frame
        extinction_frame, extinction_confidence = ExtinctionPredictor.predict_extinction_frame(intensity, frames)
        
        # Fit trend
        slope, intercept, r_squared = ExtinctionPredictor.fit_extinction_trend(intensity)
        
        # Calculate remaining intensity level
        last_valid_idx = np.where(intensity > 0)[0]
        if len(last_valid_idx) > 0:
            current_intensity = intensity[last_valid_idx[-1]]
            current_frame = frames[last_valid_idx[-1]]
        else:
            current_intensity = 0.0
            current_frame = frames[-1]
        
        # Estimate time to extinction
        frames_to_extinction = None
        if extinction_frame is not None:
            frames_to_extinction = extinction_frame - current_frame
        
        # Find extinction approach phase
        extinction_phase = PhaseClassifier.find_extinction_approach_phase(phase_result)
        extinction_phase_frames = phase_result['phase_stats'].get(extinction_phase, {}).get('frames', [])
        
        result = {
            'is_approaching_extinction': is_approaching,
            'approach_confidence': approach_confidence,
            'predicted_extinction_frame': extinction_frame,
            'extinction_confidence': extinction_confidence,
            'frames_to_extinction': frames_to_extinction,
            'intensity_decay_slope': slope,
            'intensity_trend_r_squared': r_squared,
            'current_intensity': current_intensity,
            'current_frame': current_frame,
            'extinction_phase': extinction_phase,
            'extinction_phase_frame_count': len(extinction_phase_frames)
        }
        
        return result

    @staticmethod
    def generate_extinction_report(extinction_metrics: Dict) -> str:
        """
        Generate human-readable extinction prediction report.
        
        Args:
            extinction_metrics: Dict from calculate_extinction_metrics()
            
        Returns:
            Formatted report string
        """
        report = []
        report.append("=" * 60)
        report.append("DISCHARGE EXTINCTION PREDICTION REPORT")
        report.append("=" * 60)
        
        report.append(f"\nExtinction Approach Detected: {extinction_metrics['is_approaching_extinction']}")
        report.append(f"Approach Confidence: {extinction_metrics['approach_confidence']:.2%}")
        
        if extinction_metrics['predicted_extinction_frame'] is not None:
            report.append(f"\nPredicted Extinction Frame: {extinction_metrics['predicted_extinction_frame']}")
            report.append(f"Extinction Confidence: {extinction_metrics['extinction_confidence']:.2%}")
            
            if extinction_metrics['frames_to_extinction'] is not None:
                report.append(f"Frames Until Extinction: {extinction_metrics['frames_to_extinction']}")
        else:
            report.append("\nExtinction Prediction: Insufficient data or no clear trend")
        
        report.append(f"\nIntensity Decay Rate (slope): {extinction_metrics['intensity_decay_slope']:.4f}")
        report.append(f"Trend Quality (R²): {extinction_metrics['intensity_trend_r_squared']:.4f}")
        
        report.append(f"\nCurrent Intensity Level: {extinction_metrics['current_intensity']:.1f}")
        report.append(f"Current Frame: {extinction_metrics['current_frame']}")
        
        report.append(f"\nExtinction Phase: {extinction_metrics['extinction_phase']}")
        report.append(f"Frames in Extinction Phase: {extinction_metrics['extinction_phase_frame_count']}")
        
        report.append("=" * 60)
        
        return "\n".join(report)
