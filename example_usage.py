"""
Example usage script for plasma discharge analysis.
Demonstrates single sequence analysis, batch processing, and result visualization.
"""

import sys
from pathlib import Path
from discharge_analyzer import DischargeAnalyzer
from batch_processor import BatchProcessor
import config


def example_single_sequence_analysis():
    """
    Example: Analyze a single discharge sequence.
    
    Usage:
        - Place your image sequence in: ./sample_sequences/discharge_1/
        - Images should be named: frame_001.png, frame_002.png, etc.
        - Run this example with: python example_usage.py --single
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: SINGLE SEQUENCE ANALYSIS")
    print("="*70)
    
    # Create analyzer
    analyzer = DischargeAnalyzer(enhance_contrast=True)
    
    # Example sequence path (you'll need to provide your images)
    sequence_path = "./sample_sequences/discharge_1"
    
    print(f"\nWARNING: Please ensure image sequence exists at: {sequence_path}")
    print("Images should be named: frame_001.png, frame_002.png, etc.")
    print("\nTo test with sample data:")
    print("1. Create a test image sequence with random frames")
    print("2. Update 'sequence_path' variable above")
    print("3. Run this script again")
    
    # Uncomment the following if you have sample data:
    # try:
    #     # Run analysis
    #     results = analyzer.analyze_sequence(sequence_path, verbose=True)
    #     
    #     # Generate visualizations
    #     analyzer.visualize_results(results, save_plots=True)
    #     
    #     # Export results
    #     analyzer.export_results(results)
    #     
    #     print("\n✓ Single sequence analysis complete!")
    # except FileNotFoundError as e:
    #     print(f"\n✗ Error: {e}")


def example_batch_processing():
    """
    Example: Batch process multiple discharge sequences.
    
    Usage:
        Directory structure should be:
        ./discharge_data/
          ├── sequence_001/
          │   ├── frame_001.png
        ├── sequence_002/
        │   ├── frame_001.png
        └── ...
        
        Run with: python example_usage.py --batch
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: BATCH PROCESSING")
    print("="*70)
    
    # Initialize batch processor
    batch_processor = BatchProcessor(num_workers=1)
    
    # Example root directory
    root_dir = "./discharge_data"
    
    print(f"\nWARNING: Please ensure image sequences exist at: {root_dir}")
    print("Expected directory structure:")
    print("  discharge_data/")
    print("    ├── sequence_001/ (images)")
    print("    ├── sequence_002/ (images)")
    print("    └── ...")
    
    # Uncomment the following if you have sample data:
    # try:
    #     # Process all sequences in directory
    #     results = batch_processor.batch_process(
    #         root_dir, 
    #         max_sequences=None,  # Set to N to process only first N sequences
    #         verbose=True
    #     )
    #     
    #     if results:
    #         # Generate batch summary report
    #         report_path = Path(config.OUTPUT_DIRECTORY) / "batch_report.txt"
    #         batch_processor.generate_batch_report(results, output_path=str(report_path))
    #         
    #         # Export batch summary CSV
    #         csv_path = batch_processor.export_batch_csv(results)
    #         
    #         print("\n✓ Batch processing complete!")
    #         print(f"  Results saved to: {config.OUTPUT_DIRECTORY}")
    # except FileNotFoundError as e:
    #     print(f"\n✗ Error: {e}")


def create_sample_sequence(num_frames: int = 50):
    """
    Create a synthetic sample sequence for testing.
    Generates artificial plasma discharge-like images.
    
    Args:
        num_frames: Number of frames to generate
    """
    try:
        import cv2
        import numpy as np
        
        print("\n" + "="*70)
        print("CREATING SAMPLE SEQUENCE FOR TESTING")
        print("="*70)
        
        sample_dir = Path("sample_sequences/discharge_1")
        sample_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerating {num_frames} synthetic frames...")
        
        for frame_idx in range(num_frames):
            # Create blank image
            img = np.zeros((256, 256), dtype=np.uint8)
            
            # Simulate arc trajectory (moves from left to right, growing)
            center_x = int(50 + frame_idx * 150 / num_frames)
            center_y = 128
            radius = int(10 + frame_idx * 8 / num_frames)
            
            # Add bright arc region (simplified Gaussian-like discharge)
            y, x = np.ogrid[:256, :256]
            mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
            
            # Intensity increases then decreases (simulating discharge lifecycle)
            if frame_idx < num_frames * 0.5:
                intensity = int(150 + frame_idx * 100 / (num_frames * 0.5))
            else:
                intensity = int(250 - (frame_idx - num_frames * 0.5) * 100 / (num_frames * 0.5))
            
            img[mask] = np.clip(intensity, 0, 255)
            
            # Add some noise
            noise = np.random.normal(0, 3, img.shape)
            img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
            
            # Save frame
            frame_filename = sample_dir / f"frame_{frame_idx+1:03d}.png"
            cv2.imwrite(str(frame_filename), img)
            
            if (frame_idx + 1) % 10 == 0:
                print(f"  Generated {frame_idx+1}/{num_frames} frames")
        
        print(f"\n✓ Sample sequence created at: {sample_dir}")
        print(f"  Run example with: python example_usage.py --single")
        
    except ImportError:
        print("✗ OpenCV (cv2) not available. Please install with: pip install opencv-python")


def main():
    """Main entry point for examples."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Plasma discharge analysis examples')
    parser.add_argument('--single', action='store_true', help='Run single sequence example')
    parser.add_argument('--batch', action='store_true', help='Run batch processing example')
    parser.add_argument('--create-sample', action='store_true', help='Create sample sequence for testing')
    parser.add_argument('--all', action='store_true', help='Run all examples')
    
    args = parser.parse_args()
    
    # Show configuration
    print("\n" + "="*70)
    print("CONFIGURATION SETTINGS")
    print("="*70)
    print(f"Arc Intensity Threshold: {config.ARC_INTENSITY_THRESHOLD}")
    print(f"Minimum Arc Area: {config.MIN_ARC_AREA} pixels²")
    print(f"Number of Phases: {config.NUM_PHASES}")
    print(f"Extinction Trend Window: {config.EXTINCTION_TREND_WINDOW} frames")
    print(f"Output Directory: {config.OUTPUT_DIRECTORY}")
    print("="*70)
    
    # Run examples
    if args.create_sample or args.all:
        create_sample_sequence(num_frames=50)
    
    if args.single or args.all:
        example_single_sequence_analysis()
    
    if args.batch or args.all:
        example_batch_processing()
    
    if not (args.single or args.batch or args.create_sample or args.all):
        print("\n" + "="*70)
        print("PLASMA DISCHARGE ANALYSIS - USAGE GUIDE")
        print("="*70)
        
        print("\nQUICK START:")
        print("  1. Create sample sequence:")
        print("     python example_usage.py --create-sample")
        print("  2. Run single sequence analysis:")
        print("     python example_usage.py --single")
        print("  3. Run batch processing:")
        print("     python example_usage.py --batch")
        print("  4. Run all examples:")
        print("     python example_usage.py --all")
        
        print("\nFILE STRUCTURE:")
        print("  PlasmaDischargeAnalysis/")
        print("  ├── config.py (modify for different parameters)")
        print("  ├── arc_detector.py (image processing & arc detection)")
        print("  ├── feature_extractor.py (temporal feature computation)")
        print("  ├── phase_classifier.py (discharge phase identification)")
        print("  ├── extinction_predictor.py (predict arc extinction)")
        print("  ├── visualization.py (plots & reports)")
        print("  ├── discharge_analyzer.py (main orchestrator)")
        print("  ├── batch_processor.py (batch analysis)")
        print("  └── example_usage.py (this file)")
        
        print("\nKEY CAPABILITIES:")
        print("  - Track arc position & trajectory across frames")
        print("  - Extract kinematic features (velocity, acceleration)")
        print("  - Compute intensity evolution patterns")
        print("  - Identify discharge phases (initiation → breakdown)")
        print("  - Predict arc extinction frame & timing")
        print("  - Generate comprehensive visualizations")
        print("  - Batch analyze multiple sequences")
        
        print("\nCUSTOMIZATION:")
        print("  Edit config.py to adjust:")
        print("  - ARC_INTENSITY_THRESHOLD (150-200 typical)")
        print("  - MIN_ARC_AREA, MAX_ARC_AREA (filter noise)")
        print("  - NUM_PHASES (3-4 phases recommended)")
        print("  - EXTINCTION_INTENSITY_DECAY_THRESHOLD")
        print("  - MIN_R_SQUARED_THRESHOLD (extinction confidence)")
        
        print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    main()
