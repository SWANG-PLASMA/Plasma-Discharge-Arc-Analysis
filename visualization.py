"""
Visualization module for discharge analysis results.
Creates plots and annotated images for trajectory, features, and predictions.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import config


class DischargePlotter:
    """Generates visualizations for plasma discharge analysis."""

    @staticmethod
    def plot_arc_trajectory(images: List[np.ndarray], trajectory_data: Dict, 
                           output_path: Optional[str] = None, plot_title: str = "Arc Trajectory") -> None:
        """
        Plot arc trajectory overlaid on first and last frames.
        
        Args:
            images: List of image arrays
            trajectory_data: Dict from ArcDetector.track_arc_sequence()
            output_path: Path to save figure; if None, displays interactively
            plot_title: Title for the plot
        """
        centroids = trajectory_data['centroids_array']
        frames = trajectory_data['frames']
        
        fig, axes = plt.subplots(1, 2, figsize=config.TRAJECTORY_FIGURE_SIZE, dpi=config.PLOT_DPI)
        
        # First frame with initial trajectory
        axes[0].imshow(images[0], cmap='gray')
        axes[0].set_title('Start Frame with Initial Arc')
        
        # Plot trajectory
        valid_mask = ~np.isnan(centroids[:, 0])
        if np.any(valid_mask):
            axes[0].plot(centroids[valid_mask, 0], centroids[valid_mask, 1], 
                        'r-', linewidth=2, label='Arc Trajectory')
            axes[0].scatter(centroids[valid_mask, 0], centroids[valid_mask, 1], 
                          c='yellow', s=30, alpha=0.6, label='Arc Centroid')
            axes[0].scatter(centroids[0, 0], centroids[0, 1], 
                          c='lime', s=100, marker='s', label='Start')
            
            last_valid_idx = np.where(valid_mask)[0][-1]
            axes[0].scatter(centroids[last_valid_idx, 0], centroids[last_valid_idx, 1], 
                          c='red', s=100, marker='^', label='Last Detection')
        
        axes[0].legend(loc='upper right')
        axes[0].axis('off')
        
        # Last frame
        axes[1].imshow(images[-1], cmap='gray')
        axes[1].set_title('End Frame')
        axes[1].axis('off')
        
        plt.suptitle(plot_title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=config.PLOT_DPI, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    @staticmethod
    def plot_feature_evolution(features: Dict, output_path: Optional[str] = None) -> None:
        """
        Plot temporal evolution of discharge features.
        
        Args:
            features: Dict from FeatureExtractor.extract_trajectory_features()
            output_path: Path to save figure; if None, displays interactively
        """
        frames = features['frames']
        fig, axes = plt.subplots(3, 1, figsize=config.FEATURE_FIGURE_SIZE, dpi=config.PLOT_DPI)
        
        # Velocity evolution
        velocity = features['velocity_smooth']
        axes[0].plot(frames, velocity, 'b-', linewidth=2, alpha=0.7)
        axes[0].fill_between(frames, velocity, alpha=0.3, color='blue')
        axes[0].set_ylabel('Arc Velocity (pixels/frame)', fontsize=10)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title('Arc Velocity Evolution')
        
        # Intensity evolution
        intensity = features['intensity_smooth']
        axes[1].plot(frames, intensity, 'r-', linewidth=2, alpha=0.7, label='Peak Intensity')
        axes[1].fill_between(frames, intensity, alpha=0.3, color='red')
        axes[1].set_ylabel('Peak Intensity', fontsize=10)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_title('Intensity Evolution')
        axes[1].legend()
        
        # Intensity gradient (rate of change)
        intensity_grad = features['intensity_gradient']
        axes[2].plot(frames, intensity_grad, 'g-', linewidth=2, alpha=0.7, label='Intensity Gradient')
        axes[2].fill_between(frames, intensity_grad, 0, alpha=0.3, color='green')
        axes[2].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[2].set_ylabel('dIntensity/frame', fontsize=10)
        axes[2].set_xlabel('Frame Index', fontsize=10)
        axes[2].grid(True, alpha=0.3)
        axes[2].set_title('Intensity Gradient (Dissipation Rate)')
        axes[2].legend()
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=config.PLOT_DPI, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    @staticmethod
    def plot_phase_timeline(phase_result: Dict, features: Dict, 
                           output_path: Optional[str] = None) -> None:
        """
        Plot discharge phase timeline with color coding.
        
        Args:
            phase_result: Dict from PhaseClassifier.classify_discharge_phases()
            features: Dict from FeatureExtractor.extract_trajectory_features()
            output_path: Path to save figure; if None, displays interactively
        """
        frames = features['frames']
        phase_assignments = np.array(phase_result['phase_assignments'])
        phase_names = phase_result['phase_names']
        
        # Map phase names to colors
        unique_phases = sorted(set(phase_assignments))
        phase_to_color = {phase: config.PHASE_COLORS[i % len(config.PHASE_COLORS)] 
                         for i, phase in enumerate(unique_phases)}
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=config.FEATURE_FIGURE_SIZE, dpi=config.PLOT_DPI)
        
        # Phase timeline
        colors = [phase_to_color[p] for p in phase_assignments]
        ax1.scatter(frames, [1]*len(frames), c=colors, s=100, alpha=0.7)
        
        # Add phase labels at transitions
        prev_phase = None
        for i, phase in enumerate(phase_assignments):
            if phase != prev_phase:
                ax1.axvline(x=frames[i], color='black', linestyle='--', alpha=0.5, linewidth=1)
                prev_phase = phase
        
        ax1.set_ylim(0.5, 1.5)
        ax1.set_xlim(frames[0], frames[-1])
        ax1.set_yticks([])
        ax1.set_title('Discharge Phase Timeline', fontsize=12, fontweight='bold')
        
        # Legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=phase_to_color[p], label=p) 
                          for p in sorted(set(phase_assignments))]
        ax1.legend(handles=legend_elements, loc='upper right', ncol=len(legend_elements))
        
        # Phase statistics bar chart
        intensity = features['intensity_smooth']
        phase_stats = phase_result['phase_stats']
        
        phase_names_list = list(phase_stats.keys())
        intensities = [phase_stats[p]['mean_intensity'] for p in phase_names_list]
        colors_bar = [phase_to_color[p] for p in phase_names_list]
        
        ax2.bar(range(len(phase_names_list)), intensities, color=colors_bar, alpha=0.7, edgecolor='black')
        ax2.set_xticks(range(len(phase_names_list)))
        ax2.set_xticklabels(phase_names_list, rotation=45, ha='right')
        ax2.set_ylabel('Mean Intensity', fontsize=10)
        ax2.set_title('Mean Intensity by Phase', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=config.PLOT_DPI, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    @staticmethod
    def plot_extinction_forecast(features: Dict, extinction_metrics: Dict,
                                output_path: Optional[str] = None) -> None:
        """
        Plot extinction prediction with fitted trend line.
        
        Args:
            features: Dict from FeatureExtractor.extract_trajectory_features()
            extinction_metrics: Dict from ExtinctionPredictor.calculate_extinction_metrics()
            output_path: Path to save figure; if None, displays interactively
        """
        frames = features['frames']
        intensity = features['intensity_smooth']
        
        fig, ax = plt.subplots(figsize=(12, 6), dpi=config.PLOT_DPI)
        
        # Plot actual intensity
        ax.plot(frames, intensity, 'b-', linewidth=2.5, label='Measured Intensity', marker='o', 
               markersize=4, alpha=0.6)
        
        # Plot trend line
        slope = extinction_metrics['intensity_decay_slope']
        intercept = extinction_metrics['intensity_trend_r_squared']
        r_squared = extinction_metrics['intensity_trend_r_squared']
        
        valid_mask = intensity > 0
        valid_frames = frames[valid_mask]
        if len(valid_frames) > 0:
            trend_line = slope * valid_frames + extinction_metrics['intensity_trend_r_squared']
            
            # Note: We use the calculated slope and intercept from extinction calculation
            # Recalculate for plotting
            from extinction_predictor import ExtinctionPredictor
            slope, intercept, r_squared = ExtinctionPredictor.fit_extinction_trend(intensity)
            
            trend_frames = np.linspace(valid_frames[0], valid_frames[-1], 100)
            trend_values = slope * trend_frames + intercept
            
            ax.plot(trend_frames, trend_values, 'r--', linewidth=2, 
                   label=f'Trend (R²={r_squared:.3f})', alpha=0.8)
        
        # Mark predicted extinction point
        if extinction_metrics['predicted_extinction_frame'] is not None:
            ext_frame = extinction_metrics['predicted_extinction_frame']
            ax.axvline(x=ext_frame, color='red', linestyle=':', linewidth=2, alpha=0.7)
            ax.scatter([ext_frame], [0], color='red', s=200, marker='X', 
                      label=f'Predicted Extinction (Frame {ext_frame})', zorder=5)
        
        ax.set_xlabel('Frame Index', fontsize=11)
        ax.set_ylabel('Peak Intensity', fontsize=11)
        ax.set_title('Discharge Intensity & Extinction Prediction', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=10)
        
        # Add text box with metrics
        textstr = (f"Intensity Decay: {extinction_metrics['intensity_decay_slope']:.4f}/frame\n"
                  f"Trend Quality: {r_squared:.4f}\n"
                  f"Confidence: {extinction_metrics['extinction_confidence']:.2%}")
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
               verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=config.PLOT_DPI, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    @staticmethod
    def create_annotated_frame(image: np.ndarray, arc_data: Dict, 
                             trajectory_so_far: np.ndarray) -> np.ndarray:
        """
        Create annotated frame with arc detection and trajectory overlay.
        
        Args:
            image: Grayscale image array
            arc_data: Arc properties dict from ArcDetector.detect_arc_regions()
            trajectory_so_far: (N, 2) array of previous centroid positions
            
        Returns:
            RGB annotated image
        """
        # Convert to 3-channel for annotations
        img_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        # Draw bounding box for detected arc
        if arc_data:
            for arc in arc_data:
                x, y, w, h = arc['bbox_x'], arc['bbox_y'], arc['bbox_w'], arc['bbox_h']
                cv2.rectangle(img_color, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.circle(img_color, (arc['centroid_x'], arc['centroid_y']), 5, (0, 255, 255), -1)
        
        # Draw trajectory
        for i in range(1, len(trajectory_so_far)):
            if not np.isnan(trajectory_so_far[i]).any() and not np.isnan(trajectory_so_far[i-1]).any():
                pt1 = tuple(map(int, trajectory_so_far[i-1]))
                pt2 = tuple(map(int, trajectory_so_far[i]))
                cv2.line(img_color, pt1, pt2, (255, 0, 0), 2)
        
        return img_color

    @staticmethod
    def generate_summary_report(trajectory_data: Dict, features: Dict, 
                               phase_result: Dict, extinction_metrics: Dict,
                               output_path: Optional[str] = None) -> str:
        """
        Generate comprehensive text summary report.
        
        Args:
            trajectory_data: Dict from ArcDetector.track_arc_sequence()
            features: Dict from FeatureExtractor.extract_trajectory_features()
            phase_result: Dict from PhaseClassifier.classify_discharge_phases()
            extinction_metrics: Dict from ExtinctionPredictor.calculate_extinction_metrics()
            output_path: Path to save report; if None, returns string only
            
        Returns:
            Report text
        """
        from extinction_predictor import ExtinctionPredictor
        
        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append("PLASMA DISCHARGE ANALYSIS SUMMARY REPORT")
        report_lines.append("=" * 70)
        
        report_lines.append("\n--- TRAJECTORY STATISTICS ---")
        report_lines.append(f"Total Frames: {features['num_frames']}")
        report_lines.append(f"Frames with Arc Detection: {features['frames_with_arc']}")
        report_lines.append(f"Arc Presence Ratio: {features['frames_with_arc']/features['num_frames']:.2%}")
        report_lines.append(f"Total Arc Displacement: {features['area_max']:.1f} pixels²")
        
        report_lines.append("\n--- KINEMATIC FEATURES ---")
        report_lines.append(f"Mean Arc Velocity: {features['velocity_mean']:.4f} pixels/frame")
        report_lines.append(f"Max Arc Velocity: {features['velocity_max']:.4f} pixels/frame")
        report_lines.append(f"Velocity Oscillation Freq: {features['velocity_oscillation_freq']:.4f}")
        report_lines.append(f"Velocity Oscillation Amp: {features['velocity_oscillation_amp']:.2f}")
        
        report_lines.append("\n--- INTENSITY FEATURES ---")
        report_lines.append(f"Mean Intensity: {features['intensity_mean']:.1f}")
        report_lines.append(f"Max Intensity: {features['intensity_max']:.1f}")
        report_lines.append(f"Min Intensity: {features['intensity_min']:.1f}")
        report_lines.append(f"Intensity Trend Slope: {features['intensity_trend_slope']:.4f}")
        report_lines.append(f"Intensity Trend R²: {features['intensity_trend_r2']:.4f}")
        
        report_lines.append("\n--- DISCHARGE PHASES ---")
        for phase_name, stats in phase_result['phase_stats'].items():
            report_lines.append(f"\nPhase: {phase_name}")
            report_lines.append(f"  Frames: {stats['frame_range']}")
            report_lines.append(f"  Duration: {stats['num_frames']} frames")
            report_lines.append(f"  Mean Intensity: {stats['mean_intensity']:.1f}")
            report_lines.append(f"  Mean Velocity: {stats['mean_velocity']:.4f} pixels/frame")
        
        report_lines.append("\n--- EXTINCTION PREDICTION ---")
        report_lines.extend(ExtinctionPredictor.generate_extinction_report(extinction_metrics).split('\n'))
        
        report_lines.append("\n" + "=" * 70)
        
        report_text = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
        
        return report_text
