"""
High-performance batch generation with multiprocessing,
memory management, and progress tracking.
"""
import os
import time
import numpy as np
from PIL import Image
from typing import List, Tuple, Dict, Optional, Callable
from multiprocessing import Pool, cpu_count
from dataclasses import dataclass
from tqdm import tqdm

from generator.core.config_manager import FullConfig, Difficulty
from generator.core.plate_generator import PlateGenerator
from generator.exporters.csv_exporter import CSVExporter
from generator.exporters.yolo_exporter import YOLOExporter


@dataclass
class GenerationResult:
    image: Image.Image
    metadata: Dict
    sample_id: int


class BatchGenerator:
    """
    Production batch generator with:
    - Multiprocessing support
    - Memory-efficient chunking
    - Progress tracking
    - Automatic dataset splitting
    - Multi-format export
    """

    def __init__(self, config: FullConfig):
        self.config = config
        self._generator = PlateGenerator(config)
        self._exporters = []
        
        # Format routing (no config access inside exporters)
        fmts = config.generation.export_formats
        out_dir = config.generation.output_dir
        
        if 'csv' in fmts:
            from generator.exporters.csv_exporter import CSVExporter
            self._exporters.append(CSVExporter(out_dir))
            
        if 'yolo' in fmts:
            from generator.exporters.yolo_exporter import YOLOExporter
            self._exporters.append(YOLOExporter(out_dir))
            
        if 'voc' in fmts:
            from generator.exporters.voc_exporter import PascalVOCExporter
            self._exporters.append(PascalVOCExporter(out_dir))

    def generate_and_export(
        self,
        num_samples: Optional[int] = None,
        difficulty: Optional[Difficulty] = None,
        progress_callback: Optional[Callable] = None
    ) -> Dict[str, int]:
        """
        Generate full dataset and export in configured formats.
        
        Returns:
            Dictionary with split counts
        """
        n = num_samples or self.config.generation.num_samples
        output_dir = self.config.generation.output_dir
        
        print(f"[BatchGenerator] Generating {n} plates...")
        print(f"[BatchGenerator] Output: {output_dir}")
        print(f"[BatchGenerator] Difficulty: {difficulty or self.config.generation.difficulty}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Create output subdirectories
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(output_dir, 'images', split), exist_ok=True)
        
        # Generate samples
        samples = []
        rng = np.random.RandomState(self.config.generation.seed)
        
        # Use multiprocessing if enabled
        num_workers = self.config.generation.num_workers
        batch_size = self.config.generation.batch_size
        
        if num_workers > 1 and n > batch_size * 2:
            samples = self._generate_parallel(n, rng, progress_callback)
        else:
            samples = self._generate_sequential(n, rng, progress_callback)
        
        # Split and export
        split_counts = self._split_and_export(samples)
        
        print(f"[BatchGenerator] Generation complete.")
        print(f"[BatchGenerator] Train: {split_counts['train']}, Val: {split_counts['val']}, Test: {split_counts['test']}")
        
        return split_counts

    def _generate_parallel(self, n: int, rng: np.random.RandomState, callback=None) -> List[Tuple]:
        """Generate samples using multiprocessing."""
        num_workers = self.config.generation.num_workers
        batch_size = self.config.generation.batch_size
        
        # Create chunk arguments
        chunks = []
        for i in range(0, n, batch_size):
            chunk_size = min(batch_size, n - i)
            seed = self.config.generation.seed + i
            chunks.append((chunk_size, seed, i))
        
        results = []
        
        # Use Pool for multiprocessing
        with Pool(processes=num_workers) as pool:
            for chunk_results in pool.imap_unordered(
                self._worker_process_chunk,
                [(chunk_size, seed, i, self.config) for chunk_size, seed, i in chunks]
            ):
                results.extend(chunk_results)
                if callback:
                    callback(len(results), n)
        
        # Sort by sample_id
        results.sort(key=lambda x: x[2])
        return results

    @staticmethod
    def _worker_process_chunk(args):
        """Worker function for multiprocessing (must be static)."""
        chunk_size, seed, start_id, config = args
        gen = PlateGenerator(config)
        rng = np.random.RandomState(seed)
        
        chunk_results = []
        for i in range(chunk_size):
            plate, metadata = gen.generate(sample_id=start_id + i, rng=rng)
            chunk_results.append((plate, metadata, start_id + i))
        
        return chunk_results

    def _generate_sequential(self, n: int, rng: np.random.RandomState, callback=None) -> List[Tuple]:
        """Generate samples sequentially with progress tracking."""
        results = []
        
        for i in tqdm(range(n), desc="Generating plates"):
            plate, metadata = self._generator.generate(sample_id=i, rng=rng.fork(i))
            results.append((plate, metadata, i))
            
            if callback:
                callback(i + 1, n)
        
        return results

    def _split_and_export(self, samples: List[Tuple]) -> Dict[str, int]:
        """Split dataset and export."""
        n = len(samples)
        train_ratio, val_ratio, test_ratio = self.config.generation.split_ratios
        
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        splits = {
            'train': samples[:train_end],
            'val': samples[train_end:val_end],
            'test': samples[val_end:]
        }
        
        counts = {}
        for split_name, split_samples in splits.items():
            counts[split_name] = len(split_samples)
            self._export_split(split_name, split_samples)
        
        return counts

    def _export_split(self, split_name: str, samples: List[Tuple]):
        """Export a single split."""
        output_dir = os.path.join(self.config.generation.output_dir, 'images', split_name)
        
        # Save images
        for plate, metadata, sample_id in samples:
            filename = f"{sample_id:06d}.png"
            filepath = os.path.join(output_dir, filename)
            plate.save(filepath)
        
        # Run exporters
        for exporter in self._exporters:
            exporter.export_split(split_name, samples, output_dir)