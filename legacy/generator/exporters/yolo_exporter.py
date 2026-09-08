"""
YOLO format exporter for detection training.
Format: class_id x_center y_center width height (all normalized 0-1)
"""
import os
from typing import List, Tuple


class YOLOExporter:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self._labels_dir = os.path.join(output_dir, 'labels_yolo')
        os.makedirs(self._labels_dir, exist_ok=True)

    def export_split(self, split_name: str, samples: List[Tuple], images_dir: str):
        """Export YOLO labels for a dataset split."""
        split_labels_dir = os.path.join(self._labels_dir, split_name)
        os.makedirs(split_labels_dir, exist_ok=True)
        
        for plate, metadata, sample_id in samples:
            filename = f"{sample_id:06d}.txt"
            filepath = os.path.join(split_labels_dir, filename)
            
            img_w, img_h = plate.size
            
            # Full plate bounding box (normalized)
            x_center = 0.5
            y_center = 0.5
            width = 0.9  # Plate occupies most of cropped image
            height = 0.7
            
            class_id = 0  # Single class: license plate
            
            with open(filepath, 'w') as f:
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        print(f"[YOLOExporter] Exported {split_name} YOLO labels: {split_labels_dir}")