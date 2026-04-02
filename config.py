"""
Configuration parameters for plasma discharge analysis.
Tunable parameters for arc detection, feature extraction, and prediction.
"""

# ==================== IMAGE PROCESSING ====================
# Brightness threshold for arc detection (0-255)
# Higher values detect only brightest plasma regions
ARC_INTENSITY_THRESHOLD = 150

# Morphological kernel size for denoising
MORPHOLOGICAL_KERNEL_SIZE = 5

# CLAHE (Contrast Limited Adaptive Histogram Equalization) parameters
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE = 8

# Minimum arc area (in pixels) to be considered valid
MIN_ARC_AREA = 50

# Maximum arc area (in pixels) to filter out noise/image artifacts
MAX_ARC_AREA = 50000

# ==================== FEATURE EXTRACTION ====================
# Number of past frames to use for velocity/acceleration computation
TEMPORAL_WINDOW = 5

# Smoothing window for intensity trends (frames)
SMOOTHING_WINDOW = 3

# ==================== PHASE CLUSTERING ====================
# Number of discharge phases to identify (3-4 recommended)
# 0: Initiation, 1: Stabilization, 2: Approach to extinction, 3: Breakdown
NUM_PHASES = 3

# Random seed for reproducible clustering
CLUSTERING_RANDOM_SEED = 42

# ==================== EXTINCTION PREDICTION ====================
# Minimum intensity drop rate (per frame) to indicate extinction approach
EXTINCTION_INTENSITY_DECAY_THRESHOLD = 0.03

# Minimum R² value for extinction forecast to be considered high-confidence
MIN_R_SQUARED_THRESHOLD = 0.7

# Number of frames to use for extinction trend fitting
EXTINCTION_TREND_WINDOW = 15

# Maximum frame lookahead for extinction prediction
MAX_PREDICTION_FRAMES = 50

# ==================== VISUALIZATION ====================
# DPI for saved plots
PLOT_DPI = 150

# Figure size for trajectory plots (inches)
TRAJECTORY_FIGURE_SIZE = (12, 8)

# Figure size for feature evolution plots
FEATURE_FIGURE_SIZE = (14, 6)

# Color schemes for phases
PHASE_COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']

# Colormap for intensity heatmaps
INTENSITY_COLORMAP = 'hot'

# ==================== BATCH PROCESSING ====================
# Number of parallel workers for batch processing (1 = serial)
NUM_WORKERS = 1

# Output directory for results
OUTPUT_DIRECTORY = './discharge_analysis_results'

# ==================== FILE I/O ====================
# Supported image extensions
SUPPORTED_IMAGE_EXTENSIONS = ('.png', '.tiff', '.tif', '.jpg', '.jpeg')

# Pattern for finding image sequences
# Use glob patterns like 'frame_*.png' or '*_*.tiff'
IMAGE_SEQUENCE_PATTERN = 'frame_*.png'
