#!/usr/bin/env python3
"""
Indonesian License Plate Synthetic Dataset Generator
Production-grade framework for OCR research, YOLO detection, and ANPR systems.

Usage:
    python main.py --config config/generation.yaml
    python main.py --difficulty hard --samples 10000
    python main.py --curriculum
"""
import argparse
import os
import sys
import time
import logging
from datetime import datetime

from generator.core.config_manager import FullConfig, Difficulty
from generator.core.batch_generator import BatchGenerator


def setup_logging(output_dir: str):
    """Configure logging for generation metadata."""
    log_dir = os.path.join(output_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"generation_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return log_file


def run_curriculum_generation(config: FullConfig):
    """Generate dataset using curriculum learning (easy -> hard)."""
    logging.info("Starting curriculum generation...")
    
    phases = ['easy', 'medium', 'hard']
    samples_per_phase = config.generation.num_samples // len(phases)
    
    total_generated = 0
    
    for phase in phases:
        logging.info(f"\n{'='*50}")
        logging.info(f"Phase: {phase}")
        logging.info(f"{'='*50}")
        
        phase_config = FullConfig.from_yaml("config/generation.yaml")
        phase_config.apply_difficulty(Difficulty(phase))
        phase_config.generation.num_samples = samples_per_phase
        phase_config.generation.output_dir = os.path.join(
            config.generation.output_dir, phase
        )
        
        generator = BatchGenerator(phase_config)
        split_counts = generator.generate_and_export(
            num_samples=samples_per_phase,
            difficulty=Difficulty(phase)
        )
        
        total_generated += sum(split_counts.values())
        logging.info(f"Phase {phase} complete: {split_counts}")
    
    logging.info(f"\nCurriculum generation complete. Total: {total_generated} samples")


def main():
    parser = argparse.ArgumentParser(description="Indonesian Plate Dataset Generator")
    parser.add_argument('--config', type=str, default='config/generation.yaml',
                       help='Path to configuration YAML')
    parser.add_argument('--difficulty', type=str, choices=['easy', 'medium', 'hard', 'adaptive'],
                       default=None, help='Override difficulty level')
    parser.add_argument('--samples', type=int, default=None,
                       help='Override number of samples')
    parser.add_argument('--output', type=str, default=None,
                       help='Override output directory')
    parser.add_argument('--seed', type=int, default=None,
                       help='Override random seed')
    parser.add_argument('--workers', type=int, default=None,
                       help='Override number of workers')
    parser.add_argument('--curriculum', action='store_true',
                       help='Use curriculum generation')
    parser.add_argument('--custom-text', type=str, nargs='*',
                       help='Generate plates with specific text')
    
    args = parser.parse_args()
    
    # Load configuration
    config = FullConfig.from_yaml(args.config)
    
    # YAML parses difficulty as string. Convert to Enum for consistency.
    if isinstance(config.generation.difficulty, str):
        try:
            config.generation.difficulty = Difficulty(config.generation.difficulty)
        except ValueError:
            config.generation.difficulty = Difficulty.EASY  # Fallback

    # Apply overrides
    if args.difficulty:
        diff = Difficulty(args.difficulty)
        config.apply_difficulty(diff)
        config.generation.difficulty = diff  # Sync the config object

    # Apply overrides
    if args.difficulty:
        config.apply_difficulty(Difficulty(args.difficulty))
    if args.samples:
        config.generation.num_samples = args.samples
    if args.output:
        config.generation.output_dir = args.output
    if args.seed is not None:
        config.generation.seed = args.seed
    if args.workers:
        config.generation.num_workers = args.workers
    
    # Setup logging
    log_file = setup_logging(config.generation.output_dir)
    logging.info(f"Configuration hash: {config.seed_hash()}")
    logging.info(f"Log file: {log_file}")
    logging.info(f"Generation config: {vars(config.generation)}")
    
    start_time = time.time()
    
    if args.curriculum:
        run_curriculum_generation(config)
    else:
        generator = BatchGenerator(config)
        difficulty = config.generation.difficulty
        if args.difficulty:
            difficulty = Difficulty(args.difficulty)
        
        split_counts = generator.generate_and_export(
            num_samples=config.generation.num_samples,
            difficulty=difficulty
        )
        
        logging.info(f"Generation complete: {split_counts}")
    
    elapsed = time.time() - start_time
    logging.info(f"Total time: {elapsed:.2f}s ({config.generation.num_samples / elapsed:.1f} samples/sec)")
    
    # Print summary
    print("\n" + "="*60)
    print("GENERATION SUMMARY")
    print("="*60)
    print(f"Output directory: {config.generation.output_dir}")
    print(f"Total samples: {config.generation.num_samples}")
    print(f"Difficulty: {config.generation.difficulty.value}")
    print(f"Time elapsed: {elapsed:.2f}s")
    print(f"Throughput: {config.generation.num_samples / elapsed:.1f} samples/sec")
    print(f"Configuration hash: {config.seed_hash()}")
    print("="*60)


if __name__ == "__main__":
    main()