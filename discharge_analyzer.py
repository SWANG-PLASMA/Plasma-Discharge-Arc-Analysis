"""
Main discharge analyzer orchestrator.
Coordinates arc detection, feature extraction, phase classification, and extinction prediction.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import json

from arc_detector import ArcDetector
from feature_extractor import FeatureExtractor
from phase_classifier import PhaseClassifier
from extinction_predictor import ExtinctionPredictor
from visualization import DischargePlotter
import config


class DischargeAnalyzer:
    """Main orchestrator for plasma discharge analysis pipeline."""

    def __init__(self, enhance_contrast: bool = True):
        """
        Initialize discharge analyzer with components.
        
        Args:
            enhance_contrast: Apply contrast enhancement during arc detection
        """
        self.arc_detector = ArcDetector(enhance_contrast=enhance_contrast)
        self.feature_extractor = FeatureExtractor()
        self.phase_classifier = PhaseClassifier()
        self.extinction_predictor = ExtinctionPredictor()
        self.plotter = DischargePlotter()

    def analyze_sequence(self, sequence_path: str, 
                        verbose: bool = True) -> Dict:
        """
        Complete analysis pipeline for a single image sequence.
        
        Args:
            sequence_path: Path to image folder or glob pattern
            verbose: Print progress messages
            
        Returns:
            Dictionary with all analysis results
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"Analyzing sequence: {sequence_path}")
            print(f"{'='*70}")
        
        # Step 1: Load images
        if verbose:
            print("[1/6] Loading images...")
        images, filenames = self.arc_detector.load_image_sequence(sequence_path)
        if verbose:
            print(f"  Loaded {len(images)} images")
        
        # Step 2: Track arc trajectory
        if verbose:
            print("[2/6] Detecting arcs and tracking trajectory...")
        trajectory_data = self.arc_detector.track_arc_sequence(images)
        trajectory_metrics = self.arc_detector.get_trajectory_metrics(trajectory_data)
        if verbose:
            print(f"  Arc detected in {trajectory_metrics['num_frames_with_arc']} frames")
            print(f"  Total displacement: {trajectory_metrics['total_displacement']:.2f} pixels")
        
        # Step 3: Extract features
        if verbose:
            print("[3/6] Extracting temporal features...")
        features = self.feature_extractor.extract_trajectory_features(trajectory_data)
        if verbose:
            print(f"  Mean arc velocity: {features['velocity_mean']:.4f} pixels/frame")
            print(f"  Intensity range: {features['intensity_min']:.1f} - {features['intensity_max']:.1f}")
        
        # Step 4: Classify phases
        if verbose:
            print("[4/6] Classifying discharge phases...")
        phase_result = self.phase_classifier.classify_discharge_phases(features)
        if verbose:
            print(f"  Identified {phase_result['num_clusters']} phases:")
            for phase_name, stats in phase_result['phase_stats'].items():
                print(f"    - {phase_name}: {stats['num_frames']} frames")
        
        # Step 5: Predict extinction
        if verbose:
            print("[5/6] Predicting discharge extinction...")
        extinction_metrics = self.extinction_predictor.calculate_extinction_metrics(features, phase_result)
        if verbose:
            if extinction_metrics['predicted_extinction_frame']:
                print(f"  Predicted extinction at frame {extinction_metrics['predicted_extinction_frame']}")
                print(f"  Confidence: {extinction_metrics['extinction_confidence']:.2%}")
            else:
                print(f"  Unable to predict extinction (insufficient trend)")
        
        # Step 6: Compile results
        if verbose:
            print("[6/6] Compiling results...")
        
        results = {
            'sequence_path': str(sequence_path),
            'image_count': len(images),
            'filenames': filenames,
            'trajectory_data': trajectory_data,
            'trajectory_metrics': trajectory_metrics,
            'features': features,
            'phase_result': phase_result,
            'extinction_metrics': extinction_metrics,
            'images': images  # Store images for visualization
        }
        
        if verbose:
            print("✓ Analysis complete!")
        
        return results

    def visualize_results(self, analysis_results: Dict, 
                         output_dir: str = None,
                         save_plots: bool = True) -> None:
        """
        Generate all visualizations for analysis results.
        
        Args:
            analysis_results: Dict from analyze_sequence()
            output_dir: Directory to save plots; if None uses config.OUTPUT_DIRECTORY
            save_plots: Save plots to disk if True; display if False
        """
        if output_dir is None:
            output_dir = config.OUTPUT_DIRECTORY
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        sequence_name = Path(analysis_results['sequence_path']).stem
        
        # Generate plots
        plots = {}
        
        # Trajectory plot
        if not save_plots:
            self.plotter.plot_arc_trajectory(
                analysis_results['images'],
                analysis_results['trajectory_data']
            )
        else:
            traj_path = output_path / f"{sequence_name}_01_trajectory.png"
            self.plotter.plot_arc_trajectory(
                analysis_results['images'],
                analysis_results['trajectory_data'],
                output_path=str(traj_path)
            )
            plots['trajectory'] = str(traj_path)
        
        # Feature evolution plot
        if not save_plots:
            self.plotter.plot_feature_evolution(analysis_results['features'])
        else:
            feat_path = output_path / f"{sequence_name}_02_features.png"
            self.plotter.plot_feature_evolution(
                analysis_results['features'],
                output_path=str(feat_path)
            )
            plots['features'] = str(feat_path)
        
        # Phase timeline plot
        if not save_plots:
            self.plotter.plot_phase_timeline(
                analysis_results['phase_result'],
                analysis_results['features']
            )
        else:
            phase_path = output_path / f"{sequence_name}_03_phases.png"
            self.plotter.plot_phase_timeline(
                analysis_results['phase_result'],
                analysis_results['features'],
                output_path=str(phase_path)
            )
            plots['phases'] = str(phase_path)
        
        # Extinction forecast plot
        if not save_plots:
            self.plotter.plot_extinction_forecast(
                analysis_results['features'],
                analysis_results['extinction_metrics']
            )
        else:
            extinct_path = output_path / f"{sequence_name}_04_extinction.png"
            self.plotter.plot_extinction_forecast(
                analysis_results['features'],
                analysis_results['extinction_metrics'],
                output_path=str(extinct_path)
            )
            plots['extinction'] = str(extinct_path)
        
        # Summary report
        report_path = output_path / f"{sequence_name}_summary_report.txt"
        report_text = self.plotter.generate_summary_report(
            analysis_results['trajectory_data'],
            analysis_results['features'],
            analysis_results['phase_result'],
            analysis_results['extinction_metrics'],
            output_path=str(report_path)
        )
        plots['report'] = str(report_path)
        
        print(f"\n✓ Visualizations saved to {report_path.parent}")

    def export_results(self, analysis_results: Dict, 
                      output_dir: str = None) -> Dict:
        """
        Export analysis results to CSV and JSON files.
        
        Args:
            analysis_results: Dict from analyze_sequence()
            output_dir: Directory to save files; if None uses config.OUTPUT_DIRECTORY
            
        Returns:
            Dictionary with exported file paths
        """
        if output_dir is None:
            output_dir = config.OUTPUT_DIRECTORY
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        sequence_name = Path(analysis_results['sequence_path']).stem
        exported_files = {}
        
        # Export trajectory data as CSV
        import pandas as pd
        trajectory_df = pd.DataFrame({
            'frame': analysis_results['trajectory_data']['frames'],
            'centroid_x': [c[0] if c[0] is not None else np.nan 
                         for c in analysis_results['trajectory_data']['centroids']],
            'centroid_y': [c[1] if c[1] is not None else np.nan 
                         for c in analysis_results['trajectory_data']['centroids']],
            'area': analysis_results['trajectory_data']['areas'],
            'radius': analysis_results['trajectory_data']['radii'],
            'peak_intensity': analysis_results['trajectory_data']['peak_intensities'],
            'mean_intensity': analysis_results['trajectory_data']['mean_intensities']
        })
        
        traj_csv = output_path / f"{sequence_name}_trajectory.csv"
        trajectory_df.to_csv(traj_csv, index=False)
        exported_files['trajectory'] = str(traj_csv)
        
        # Export features as CSV
        features_df = pd.DataFrame({
            'frame': analysis_results['features']['frames'],
            'velocity': analysis_results['features']['velocity_smooth'],
            'intensity': analysis_results['features']['intensity_smooth'],
            'intensity_gradient': analysis_results['features']['intensity_gradient'],
            'area': analysis_results['features']['area']
        })
        
        feat_csv = output_path / f"{sequence_name}_features.csv"
        features_df.to_csv(feat_csv, index=False)
        exported_files['features'] = str(feat_csv)
        
        # Export phase assignments
        phase_df = pd.DataFrame({
            'frame': analysis_results['features']['frames'],
            'phase': analysis_results['phase_result']['phase_assignments']
        })
        
        phase_csv = output_path / f"{sequence_name}_phases.csv"
        phase_df.to_csv(phase_csv, index=False)
        exported_files['phases'] = str(phase_csv)
        
        # Export extinction metrics as JSON
        extinction_dict = analysis_results['extinction_metrics'].copy()
        extinction_dict['frames_to_extinction'] = int(extinction_dict['frames_to_extinction']) \
            if extinction_dict['frames_to_extinction'] is not None else None
        extinction_dict['predicted_extinction_frame'] = int(extinction_dict['predicted_extinction_frame']) \
            if extinction_dict['predicted_extinction_frame'] is not None else None
        
        extinct_json = output_path / f"{sequence_name}_extinction.json"
        with open(extinct_json, 'w') as f:
            json.dump(extinction_dict, f, indent=2)
        exported_files['extinction'] = str(extinct_json)
        
        print(f"\n✓ Results exported to {output_path}")
        
        return exported_files
