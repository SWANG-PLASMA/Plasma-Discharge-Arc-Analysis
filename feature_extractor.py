"""
Feature extraction module for discharge characteristics.
Computes temporal features from arc trajectory and intensity data.
"""

import numpy as np
from typing import Dict, Tuple
from scipy import signal
import config


class FeatureExtractor:
    """Extracts temporal and spatial features from discharge trajectories."""

    @staticmethod
    def compute_velocity(centroids: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """
        Compute arc velocity (pixels/frame) from centroid trajectory.
        
        Args:
            centroids: Nx2 array of (x, y) positions
            frames: N-length array of frame indices
            
        Returns:
            N-length array of velocities; NaN where position is missing
        """
        velocities = np.full(len(centroids), np.nan)
        
        for i in range(1, len(centroids)):
            if not np.isnan(centroids[i]).any() and not np.isnan(centroids[i-1]).any():
                dx = centroids[i][0] - centroids[i-1][0]
                dy = centroids[i][1] - centroids[i-1][1]
                velocities[i] = np.sqrt(dx**2 + dy**2)
        
        return velocities

    @staticmethod
    def compute_acceleration(velocities: np.ndarray) -> np.ndarray:
        """
        Compute arc acceleration from velocities.
        
        Args:
            velocities: N-length array of velocities
            
        Returns:
            N-length array of accelerations; NaN where undefined
        """
        accelerations = np.full(len(velocities), np.nan)
        
        for i in range(1, len(velocities)):
            if not np.isnan(velocities[i]) and not np.isnan(velocities[i-1]):
                accelerations[i] = velocities[i] - velocities[i-1]
        
        return accelerations

    @staticmethod
    def compute_intensity_gradient(intensities: np.ndarray) -> np.ndarray:
        """
        Compute frame-to-frame intensity change rate.
        
        Args:
            intensities: N-length array of intensity values
            
        Returns:
            N-length array of intensity gradients
        """
        gradients = np.full(len(intensities), np.nan)
        
        for i in range(1, len(intensities)):
            if intensities[i] > 0 and intensities[i-1] > 0:
                gradients[i] = (intensities[i] - intensities[i-1]) / intensities[i-1]
        
        return gradients

    @staticmethod
    def smooth_array(data: np.ndarray, window_size: int = 3) -> np.ndarray:
        """
        Smooth array using moving average, preserving NaN values.
        
        Args:
            data: Input array
            window_size: Smoothing window size
            
        Returns:
            Smoothed array
        """
        if window_size < 2:
            return data
        
        smoothed = np.full_like(data, np.nan)
        half_window = window_size // 2
        
        for i in range(len(data)):
            start_idx = max(0, i - half_window)
            end_idx = min(len(data), i + half_window + 1)
            window_data = data[start_idx:end_idx]
            valid_data = window_data[~np.isnan(window_data)]
            
            if len(valid_data) > 0:
                smoothed[i] = np.mean(valid_data)
        
        return smoothed

    @staticmethod
    def compute_oscillation_frequency(data: np.ndarray, frame_rate: float = 1.0) -> Tuple[float, float]:
        """
        Estimate dominant oscillation frequency using FFT.
        
        Args:
            data: Time series data (1D array)
            frame_rate: Frames per unit time (default 1.0 = samples per frame)
            
        Returns:
            Tuple of (dominant_frequency, amplitude)
        """
        # Remove NaN values
        valid_data = data[~np.isnan(data)]
        
        if len(valid_data) < 4:
            return 0.0, 0.0
        
        # Detrend and compute FFT
        detrended = signal.detrend(valid_data)
        fft_result = np.fft.fft(detrended)
        freqs = np.fft.fftfreq(len(detrended), 1/frame_rate)
        
        # Get positive frequencies
        positive_idx = freqs > 0
        freqs_positive = freqs[positive_idx]
        magnitude = np.abs(fft_result[positive_idx])
        
        if len(magnitude) == 0:
            return 0.0, 0.0
        
        # Find dominant frequency
        dominant_idx = np.argmax(magnitude)
        dominant_freq = freqs_positive[dominant_idx]
        dominant_amp = magnitude[dominant_idx] / len(valid_data)
        
        return dominant_freq, dominant_amp

    @staticmethod
    def extract_trajectory_features(trajectory_data: Dict) -> Dict:
        """
        Compute comprehensive trajectory features.
        
        Args:
            trajectory_data: Output from ArcDetector.track_arc_sequence()
            
        Returns:
            Dictionary of extracted features
        """
        centroids = trajectory_data['centroids_array']
        areas = np.array(trajectory_data['areas'])
        peak_intensities = np.array(trajectory_data['peak_intensities'])
        mean_intensities = np.array(trajectory_data['mean_intensities'])
        frames = np.array(trajectory_data['frames'])
        
        # Compute kinematic features
        velocities = FeatureExtractor.compute_velocity(centroids, frames)
        accelerations = FeatureExtractor.compute_acceleration(velocities)
        
        # Compute intensity features
        intensity_gradients = FeatureExtractor.compute_intensity_gradient(peak_intensities)
        
        # Smooth features
        velocity_smooth = FeatureExtractor.smooth_array(velocities, config.SMOOTHING_WINDOW)
        intensity_smooth = FeatureExtractor.smooth_array(peak_intensities, config.SMOOTHING_WINDOW)
        
        # Compute oscillation metrics
        velocity_freq, velocity_amp = FeatureExtractor.compute_oscillation_frequency(velocities)
        intensity_freq, intensity_amp = FeatureExtractor.compute_oscillation_frequency(peak_intensities)
        
        # Compute trend metrics (linear fit on second half of sequence)
        n_frames = len(frames)
        start_idx = n_frames // 2
        
        intensity_trend_slope = np.nan
        intensity_trend_r2 = np.nan
        
        if start_idx < n_frames - 1:
            valid_mask = ~np.isnan(peak_intensities[start_idx:]) & (peak_intensities[start_idx:] > 0)
            if np.sum(valid_mask) > 2:
                x_data = frames[start_idx:][valid_mask]
                y_data = peak_intensities[start_idx:][valid_mask]
                
                if len(x_data) > 1:
                    coeffs = np.polyfit(x_data, y_data, 1)
                    intensity_trend_slope = coeffs[0]
                    
                    # Calculate R²
                    y_pred = np.polyval(coeffs, x_data)
                    ss_res = np.sum((y_data - y_pred) ** 2)
                    ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
                    if ss_tot > 0:
                        intensity_trend_r2 = 1 - (ss_res / ss_tot)
        
        features = {
            # Kinematic features
            'velocity': velocity_smooth,
            'acceleration': accelerations,
            'velocity_smooth': velocity_smooth,
            'velocity_mean': np.nanmean(velocities),
            'velocity_max': np.nanmax(velocities) if not np.all(np.isnan(velocities)) else 0,
            'velocity_std': np.nanstd(velocities),
            'velocity_oscillation_freq': velocity_freq,
            'velocity_oscillation_amp': velocity_amp,
            
            # Intensity features
            'peak_intensity': peak_intensities,
            'mean_intensity': mean_intensities,
            'intensity_smooth': intensity_smooth,
            'intensity_gradient': intensity_gradients,
            'intensity_mean': np.nanmean(peak_intensities),
            'intensity_max': np.max(peak_intensities) if len(peak_intensities) > 0 else 0,
            'intensity_min': np.min(peak_intensities[peak_intensities > 0]) if np.any(peak_intensities > 0) else 0,
            'intensity_trend_slope': intensity_trend_slope,
            'intensity_trend_r2': intensity_trend_r2,
            'intensity_oscillation_freq': intensity_freq,
            'intensity_oscillation_amp': intensity_amp,
            
            # Morphological features
            'area': areas,
            'area_mean': np.mean(areas[areas > 0]) if np.any(areas > 0) else 0,
            'area_max': np.max(areas),
            
            # Temporal features
            'num_frames': len(frames),
            'frames_with_arc': np.sum(areas > 0),
            'frames': frames
        }
        
        return features
