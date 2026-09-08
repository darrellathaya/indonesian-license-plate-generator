"""
CSV label exporter for CRNN/CTC training.
Format: filename,plate_text
"""
import os
import csv
from typing import List, Tuple


class CSVExporter:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self._labels_dir = os.path.join(output_dir, 'labels')
        os.makedirs(self._labels_dir, exist_ok=True)

    def export_split(self, split_name: str, samples: List[Tuple], images_dir: str):
        """Export CSV for a dataset split."""
        csv_path = os.path.join(self._labels_dir, f"{split_name}.csv")
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['filename', 'plate_text'])
            
            for plate, metadata, sample_id in samples:
                filename = f"{sample_id:06d}.png"
                plate_text = metadata['plate_text'].replace(' ', '')
                writer.writerow([filename, plate_text])
        
        print(f"[CSVExporter] Exported {split_name} labels: {csv_path}")