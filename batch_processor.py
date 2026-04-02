"""
Batch processing module for analyzing multiple discharge sequences.
Orchestrates analysis of image sequence collections and aggregates results.
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import json
import pandas as pd
from multiprocessing import Pool

from discharge_analyzer import DischargeAnalyzer
import config


class BatchProcessor:
    """Processes multiple discharge sequences and aggregates results."""

    def __init__(self, num_workers: int = None):
        """
        Initialize batch processor.
        
        Args:
            num_workers: Number of parallel workers; defaults to config.NUM_WORKERS
        """
        self.num_workers = num_workers or config.NUM_WORKERS
        self.analyzer = DischargeAnalyzer()

    def find_sequences(self, root_dir: str) -> List[str]:
        """
        Recursively find image sequences in directory structure.
        Assumes each subdirectory is a sequence or contains images.
        
        Args:
            root_dir: Root directory to search
            
        Returns:
            List of paths to image sequences
        """
        root_path = Path(root_dir)
        sequences = []
        
        for subdir in root_path.iterdir():
            if subdir.is_dir():
                # Check if this directory contains images
                image_files = [f for f in subdir.iterdir() 
                             if f.suffix.lower() in config.SUPPORTED_IMAGE_EXTENSIONS]
                if image_files:
                    sequences.append(str(subdir))
        
        return sorted(sequences)

    def process_single_sequence(self, sequence_path: str, 
                               save_visualizations: bool = True,
                               save_exports: bool = True) -> Dict:
        """
        Process a single discharge sequence.
        
        Args:
            sequence_path: Path to image sequence
            save_visualizations: Generate and save plots
            save_exports: Export results to CSV/JSON
            
        Returns:
            Analysis results dictionary
        """
        try:
            # Run analysis
            analysis_results = self.analyzer.analyze_sequence(sequence_path, verbose=True)
            
            # Visualizations
            if save_visualizations:
                self.analyzer.visualize_results(analysis_results, save_plots=True)
            
            # Export results
            if save_exports:
                self.analyzer.export_results(analysis_results)
            
            return analysis_results
        
        except Exception as e:
            print(f"✗ Error processing {sequence_path}: {str(e)}")
            return None

    def batch_process(self, root_dir: str, 
                     max_sequences: Optional[int] = None,
                     verbose: bool = True) -> List[Dict]:
        """
        Process multiple discharge sequences in batch.
        
        Args:
            root_dir: Root directory containing sequences
            max_sequences: Limit number of sequences to process (for testing)
            verbose: Print progress information
            
        Returns:
            List of analysis result dictionaries
        """
        # Find all sequences
        sequences = self.find_sequences(root_dir)
        
        if not sequences:
            print(f"No sequences found in {root_dir}")
            return []
        
        if max_sequences:
            sequences = sequences[:max_sequences]
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"BATCH PROCESSING: {len(sequences)} sequences")
            print(f"{'='*70}\n")
        
        results = []
        
        if self.num_workers == 1:
            # Serial processing
            for i, seq_path in enumerate(sequences):
                if verbose:
                    print(f"\n[{i+1}/{len(sequences)}] ", end='')
                result = self.process_single_sequence(seq_path)
                if result is not None:
                    results.append(result)
        else:
            # Parallel processing (not implemented for simplicity)
            print(f"Parallel processing with {self.num_workers} workers not yet implemented")
            print("Using serial processing instead...")
            for i, seq_path in enumerate(sequences):
                if verbose:
                    print(f"\n[{i+1}/{len(sequences)}] ", end='')
                result = self.process_single_sequence(seq_path)
                if result is not None:
                    results.append(result)
        
        return results

    def generate_batch_report(self, results: List[Dict], 
                            output_path: Optional[str] = None) -> str:
        """
        Generate summary report for batch processing results.
        
        Args:
            results: List of analysis results from batch_process()
            output_path: Path to save report
            
        Returns:
            Report text
        """
        if not results:
            return "No results to report."
        
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("BATCH PROCESSING SUMMARY REPORT")
        report_lines.append("=" * 80)
        report_lines.append(f"\nTotal Sequences Processed: {len(results)}")
        
        # Aggregate metrics
        total_frames = 0
        total_arc_frames = 0
        extinction_predictions = []
        extinction_confidences = []
        all_velocities = []
        all_intensities = []
        
        report_lines.append("\n--- PER-SEQUENCE SUMMARY ---\n")
        
        for i, result in enumerate(results, 1):
            seq_name = Path(result['sequence_path']).stem
            report_lines.append(f"Sequence {i}: {seq_name}")
            report_lines.append(f"  Frames: {result['image_count']}")
            report_lines.append(f"  Arc Frames: {result['trajectory_metrics']['num_frames_with_arc']}")
            report_lines.append(f"  Mean Velocity: {result['features']['velocity_mean']:.4f} px/fr")
            report_lines.append(f"  Intensity Range: {result['features']['intensity_min']:.0f} - {result['features']['intensity_max']:.0f}")
            
            if result['extinction_metrics']['predicted_extinction_frame']:
                report_lines.append(f"  Predicted Extinction: Frame {result['extinction_metrics']['predicted_extinction_frame']} "
                                  f"(conf: {result['extinction_metrics']['extinction_confidence']:.2%})")
            else:
                report_lines.append(f"  Predicted Extinction: Unable to predict")
            
            report_lines.append("")
            
            # Aggregate for statistics
            total_frames += result['image_count']
            total_arc_frames += result['trajectory_metrics']['num_frames_with_arc']
            
            if result['extinction_metrics']['predicted_extinction_frame']:
                extinction_predictions.append(result['extinction_metrics']['predicted_extinction_frame'])
                extinction_confidences.append(result['extinction_metrics']['extinction_confidence'])
            
            all_velocities.extend(result['features']['velocity'][~np.isnan(result['features']['velocity'])])
            all_intensities.extend(result['features']['intensity'][result['features']['intensity'] > 0])
        
        # Aggregate statistics
        report_lines.append("--- AGGREGATE STATISTICS ---\n")
        report_lines.append(f"Total Frames Analyzed: {total_frames}")
        report_lines.append(f"Total Arc Frames: {total_arc_frames}")
        report_lines.append(f"Average Arc Presence: {total_arc_frames/total_frames:.2%}")
        
        if all_velocities:
            report_lines.append(f"\nVelocity Statistics:")
            report_lines.append(f"  Mean: {np.mean(all_velocities):.4f} pixels/frame")
            report_lines.append(f"  Std Dev: {np.std(all_velocities):.4f}")
            report_lines.append(f"  Range: {np.min(all_velocities):.4f} - {np.max(all_velocities):.4f}")
        
        if all_intensities:
            report_lines.append(f"\nIntensity Statistics:")
            report_lines.append(f"  Mean: {np.mean(all_intensities):.1f}")
            report_lines.append(f"  Std Dev: {np.std(all_intensities):.1f}")
            report_lines.append(f"  Range: {np.min(all_intensities):.1f} - {np.max(all_intensities):.1f}")
        
        if extinction_predictions:
            report_lines.append(f"\nExtinction Prediction Statistics:")
            report_lines.append(f"  Sequences with Predictions: {len(extinction_predictions)}/{len(results)}")
            report_lines.append(f"  Mean Predicted Frame: {np.mean(extinction_predictions):.0f}")
            report_lines.append(f"  Mean Confidence: {np.mean(extinction_confidences):.2%}")
        
        report_lines.append("\n" + "=" * 80)
        
        report_text = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
            print(f"\n✓ Batch report saved to {output_path}")
        
        return report_text

    def export_batch_csv(self, results: List[Dict], 
                        output_path: Optional[str] = None) -> str:
        """
        Export batch results as CSV summary table.
        
        Args:
            results: List of analysis results from batch_process()
            output_path: Path to save CSV; if None uses default
            
        Returns:
            Path to saved CSV file
        """
        if not results:
            print("No results to export.")
            return None
        
        data_rows = []
        
        for result in results:
            seq_name = Path(result['sequence_path']).stem
            
            row = {
                'sequence_name': seq_name,
                'total_frames': result['image_count'],
                'arc_frames': result['trajectory_metrics']['num_frames_with_arc'],
                'arc_presence_ratio': result['trajectory_metrics']['arc_presence_ratio'],
                'mean_velocity': result['features']['velocity_mean'],
                'max_velocity': result['features']['velocity_max'],
                'mean_intensity': result['features']['intensity_mean'],
                'intensity_min': result['features']['intensity_min'],
                'intensity_max': result['features']['intensity_max'],
                'intensity_trend_slope': result['features']['intensity_trend_slope'],
                'intensity_trend_r2': result['features']['intensity_trend_r2'],
                'num_phases': result['phase_result']['num_clusters'],
                'predicted_extinction_frame': result['extinction_metrics']['predicted_extinction_frame'],
                'extinction_confidence': result['extinction_metrics']['extinction_confidence'],
                'frames_to_extinction': result['extinction_metrics']['frames_to_extinction']
            }
            data_rows.append(row)
        
        df = pd.DataFrame(data_rows)
        
        if output_path is None:
            output_dir = Path(config.OUTPUT_DIRECTORY)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / "batch_summary.csv"
        
        df.to_csv(output_path, index=False)
        print(f"\n✓ Batch CSV exported to {output_path}")
        
        return str(output_path)
