"""
Arc detection and trajectory tracking module.
Processes image sequences to detect plasma arc regions and track their centroids.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import config


class ArcDetector:
    """Detects and tracks plasma discharge arcs in image sequences."""

    def __init__(self, enhance_contrast: bool = True):
        """
        Initialize arc detector.
        
        Args:
            enhance_contrast: Apply CLAHE contrast enhancement if True
        """
        self.enhance_contrast = enhance_contrast
        self.clahe = cv2.createCLAHE(
            clipLimit=config.CLAHE_CLIP_LIMIT,
            tileGridSize=(config.CLAHE_TILE_SIZE, config.CLAHE_TILE_SIZE)
        )
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (config.MORPHOLOGICAL_KERNEL_SIZE, config.MORPHOLOGICAL_KERNEL_SIZE)
        )

    def load_image_sequence(self, sequence_path: str) -> Tuple[List[np.ndarray], List[str]]:
        """
        Load image sequence from folder or file list.
        
        Args:
            sequence_path: Path to folder containing images or glob pattern
            
        Returns:
            Tuple of (images list, frame filenames list)
        """
        path = Path(sequence_path)
        
        # If it's a directory, load all supported images
        if path.is_dir():
            image_files = sorted([
                f for f in path.iterdir()
                if f.suffix.lower() in config.SUPPORTED_IMAGE_EXTENSIONS
            ])
        else:
            # Interpret as glob pattern from parent directory
            parent = path.parent
            pattern = path.name
            image_files = sorted([
                f for f in parent.glob(pattern)
                if f.suffix.lower() in config.SUPPORTED_IMAGE_EXTENSIONS
            ])
        
        if not image_files:
            raise ValueError(f"No images found in {sequence_path}")
        
        images = []
        filenames = []
        
        for img_file in image_files:
            # Load as grayscale
            img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"Warning: Could not load {img_file}")
                continue
            images.append(img)
            filenames.append(img_file.name)
        
        return images, filenames

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image: enhance contrast and normalize.
        
        Args:
            image: Input grayscale image (0-255)
            
        Returns:
            Preprocessed image (0-255)
        """
        # Apply CLAHE if enabled
        if self.enhance_contrast and len(image.shape) == 2:
            processed = self.clahe.apply(image)
        else:
            processed = image.copy()
        
        return processed

    def detect_arc_regions(self, image: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Detect plasma arc regions in a single image.
        
        Args:
            image: Input grayscale image (0-255)
            
        Returns:
            Tuple of (binary mask, list of arc dictionaries with properties)
        """
        # Preprocess
        processed = self.preprocess_image(image)
        
        # Threshold to isolate bright regions (arc)
        _, binary_mask = cv2.threshold(
            processed,
            config.ARC_INTENSITY_THRESHOLD,
            255,
            cv2.THRESH_BINARY
        )
        
        # Morphological operations to clean up
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, self.kernel, iterations=1)
        
        # Find connected components
        num_labels, labels_img = cv2.connectedComponents(binary_mask)
        
        arc_regions = []
        
        # Process each connected component
        for label_id in range(1, num_labels):  # Skip background (0)
            component_mask = (labels_img == label_id).astype(np.uint8) * 255
            
            # Calculate area
            area = np.sum(component_mask) // 255
            
            # Filter by area constraints
            if area < config.MIN_ARC_AREA or area > config.MAX_ARC_AREA:
                continue
            
            # Calculate centroid using moments
            M = cv2.moments(component_mask)
            if M["m00"] == 0:
                continue
            
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Find bounding box
            contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            
            x, y, w, h = cv2.boundingRect(contours[0])
            
            # Calculate radius as average of semi-axes
            radius = np.sqrt(area / np.pi)
            
            # Calculate peak intensity in the region
            peak_intensity = np.max(image[component_mask == 255])
            mean_intensity = np.mean(image[component_mask == 255])
            
            arc_regions.append({
                'centroid_x': cx,
                'centroid_y': cy,
                'bbox_x': x,
                'bbox_y': y,
                'bbox_w': w,
                'bbox_h': h,
                'area': area,
                'radius': radius,
                'peak_intensity': peak_intensity,
                'mean_intensity': mean_intensity,
                'label_id': label_id
            })
        
        return binary_mask, arc_regions

    def track_arc_sequence(self, images: List[np.ndarray]) -> Dict:
        """
        Track arc trajectories across image sequence.
        
        Args:
            images: List of grayscale images (0-255)
            
        Returns:
            Dictionary with trajectory data: frame_id -> arc properties
        """
        trajectory_data = {
            'frames': [],
            'centroids': [],
            'areas': [],
            'radii': [],
            'peak_intensities': [],
            'mean_intensities': []
        }
        
        for frame_idx, image in enumerate(images):
            _, arc_regions = self.detect_arc_regions(image)
            
            # If multiple arcs detected, keep the largest one (most prominent discharge)
            if arc_regions:
                best_arc = max(arc_regions, key=lambda x: x['area'])
                trajectory_data['frames'].append(frame_idx)
                trajectory_data['centroids'].append((best_arc['centroid_x'], best_arc['centroid_y']))
                trajectory_data['areas'].append(best_arc['area'])
                trajectory_data['radii'].append(best_arc['radius'])
                trajectory_data['peak_intensities'].append(best_arc['peak_intensity'])
                trajectory_data['mean_intensities'].append(best_arc['mean_intensity'])
            else:
                # No arc detected in this frame - could be pre-ignition or post-extinction
                trajectory_data['frames'].append(frame_idx)
                trajectory_data['centroids'].append((None, None))
                trajectory_data['areas'].append(0)
                trajectory_data['radii'].append(0)
                trajectory_data['peak_intensities'].append(0)
                trajectory_data['mean_intensities'].append(0)
        
        # Convert to numpy arrays for easier manipulation
        trajectory_data['centroids_array'] = np.array([
            c if c[0] is not None else [np.nan, np.nan] for c in trajectory_data['centroids']
        ], dtype=float)
        
        return trajectory_data

    def get_trajectory_metrics(self, trajectory_data: Dict) -> Dict:
        """
        Calculate trajectory-based metrics.
        
        Args:
            trajectory_data: Output from track_arc_sequence()
            
        Returns:
            Dictionary with trajectory metrics
        """
        centroids = trajectory_data['centroids_array']
        frames = np.array(trajectory_data['frames'])
        
        # Calculate arc displacements between frames
        displacements = []
        for i in range(1, len(centroids)):
            if not np.isnan(centroids[i]).any() and not np.isnan(centroids[i-1]).any():
                dx = centroids[i][0] - centroids[i-1][0]
                dy = centroids[i][1] - centroids[i-1][1]
                displacement = np.sqrt(dx**2 + dy**2)
                displacements.append(displacement)
            else:
                displacements.append(np.nan)
        
        metrics = {
            'total_displacement': np.nansum(displacements),
            'max_displacement': np.nanmax(displacements) if displacements else 0,
            'mean_displacement': np.nanmean(displacements),
            'num_frames_with_arc': np.sum(~np.isnan(centroids[:, 0])),
            'arc_presence_ratio': np.sum(~np.isnan(centroids[:, 0])) / len(centroids)
        }
        
        return metrics
