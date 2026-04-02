"""
Discharge phase classification module.
Identifies discharge phases (initiation, stabilization, approach to extinction, breakdown) 
using unsupervised clustering.
"""

import numpy as np
from typing import Dict, List, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import config


class PhaseClassifier:
    """Classifies discharge phases using unsupervised clustering."""

    @staticmethod
    def prepare_clustering_features(features: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare feature matrix for clustering.
        
        Args:
            features: Dict from FeatureExtractor.extract_trajectory_features()
            
        Returns:
            Tuple of (feature_matrix, valid_frame_indices)
        """
        num_frames = features['num_frames']
        
        # Stack features: velocity, intensity, intensity_gradient
        velocity = features['velocity_smooth']
        intensity = features['intensity_smooth']
        intensity_grad = features['intensity_gradient']
        
        # Replace NaN with 0 for clustering
        velocity_filled = np.nan_to_num(velocity, nan=0.0)
        intensity_filled = np.nan_to_num(intensity, nan=0.0)
        intensity_grad_filled = np.nan_to_num(intensity_grad, nan=0.0)
        
        # Normalize intensity to 0-1 range
        intensity_max = np.max(intensity_filled)
        if intensity_max > 0:
            intensity_filled = intensity_filled / intensity_max
        
        # Stack into feature matrix
        feature_matrix = np.vstack([
            velocity_filled,
            intensity_filled,
            intensity_grad_filled
        ]).T  # Shape: (num_frames, 3)
        
        valid_indices = np.arange(num_frames)
        
        return feature_matrix, valid_indices

    @staticmethod
    def cluster_phases(feature_matrix: np.ndarray, n_clusters: int = None) -> np.ndarray:
        """
        Perform K-means clustering on features to identify discharge phases.
        
        Args:
            feature_matrix: (N, M) array of N samples with M features
            n_clusters: Number of clusters; defaults to config.NUM_PHASES
            
        Returns:
            Array of cluster labels (0 to n_clusters-1)
        """
        if n_clusters is None:
            n_clusters = config.NUM_PHASES
        
        # Standardize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(feature_matrix)
        
        # Perform K-means clustering
        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=config.CLUSTERING_RANDOM_SEED,
            n_init=10
        )
        labels = kmeans.fit_predict(features_scaled)
        
        return labels

    @staticmethod
    def identify_phase_order(labels: np.ndarray, intensity: np.ndarray) -> Dict:
        """
        Identify the order of phases based on typical discharge progression.
        Typically: low intensity (initiation) -> high intensity (stabilization) -> 
        declining intensity (approach to extinction)
        
        Args:
            labels: Cluster labels from cluster_phases()
            intensity: Intensity values for each frame
            
        Returns:
            Dictionary mapping label -> phase_name
        """
        unique_labels = np.unique(labels)
        phase_intensities = {}
        
        for label in unique_labels:
            mask = labels == label
            phase_intensities[label] = np.mean(intensity[mask])
        
        # Sort by intensity to identify phases
        sorted_phases = sorted(phase_intensities.items(), key=lambda x: x[1])
        
        phase_names = {
            sorted_phases[0][0]: 'initiation',           # Lowest intensity
        }
        
        if len(sorted_phases) > 1:
            phase_names[sorted_phases[-1][0]] = 'breakdown'  # Highest intensity
            
            if len(sorted_phases) > 2:
                # Middle phases
                for i in range(1, len(sorted_phases) - 1):
                    phase_names[sorted_phases[i][0]] = f'phase_{i}'
        
        return phase_names

    @staticmethod
    def classify_discharge_phases(features: Dict) -> Dict:
        """
        Complete phase classification pipeline.
        
        Args:
            features: Dict from FeatureExtractor.extract_trajectory_features()
            
        Returns:
            Dictionary with phase information
        """
        # Prepare features for clustering
        feature_matrix, valid_indices = PhaseClassifier.prepare_clustering_features(features)
        
        # Perform clustering
        labels = PhaseClassifier.cluster_phases(feature_matrix, config.NUM_PHASES)
        
        # Identify phase order
        intensity = np.nan_to_num(features['intensity_smooth'], nan=0.0)
        phase_names = PhaseClassifier.identify_phase_order(labels, intensity)
        
        # Create phase assignment for each frame
        phase_assignments = []
        for label in labels:
            phase_assignments.append(phase_names.get(label, 'unknown'))
        
        # Calculate phase statistics
        phase_stats = {}
        for phase_name in set(phase_assignments):
            mask = np.array(phase_assignments) == phase_name
            phase_stats[phase_name] = {
                'frames': np.where(mask)[0],
                'num_frames': np.sum(mask),
                'frame_range': (np.min(np.where(mask)[0]), np.max(np.where(mask)[0])),
                'mean_intensity': np.mean(intensity[mask]),
                'mean_velocity': np.nanmean(features['velocity'][mask]),
                'intensity_trend': np.nanmean(features['intensity_gradient'][mask])
            }
        
        result = {
            'phase_labels': labels,
            'phase_names': phase_names,
            'phase_assignments': phase_assignments,
            'phase_stats': phase_stats,
            'num_clusters': len(np.unique(labels))
        }
        
        return result

    @staticmethod
    def find_extinction_approach_phase(phase_result: Dict) -> str:
        """
        Identify which phase represents approach to extinction.
        Typically characterized by declining intensity and increasing volatility.
        
        Args:
            phase_result: Dict from classify_discharge_phases()
            
        Returns:
            Phase name that represents extinction approach
        """
        phase_stats = phase_result['phase_stats']
        
        # Find phase with lowest intensity but not initiation
        candidates = []
        for phase_name, stats in phase_stats.items():
            if 'initiation' not in phase_name:
                # Look for declining intensity trend
                if stats['intensity_trend'] < 0:
                    candidates.append((phase_name, stats['mean_intensity']))
        
        if candidates:
            # Return phase with lowest intensity among declining phases
            return min(candidates, key=lambda x: x[1])[0]
        
        # Fallback: return phase with overall lowest intensity
        return min(phase_stats.items(), key=lambda x: x[1]['mean_intensity'])[0]
