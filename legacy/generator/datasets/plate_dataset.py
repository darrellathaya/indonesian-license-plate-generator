"""
PyTorch Dataset for CRNN training with CTC loss.
Supports on-the-fly augmentation and curriculum learning.
"""
import os
import csv
import numpy as np
from PIL import Image
from typing import Dict, List, Optional, Callable
import torch
from torch.utils.data import Dataset, DataLoader


class PlateDataset(Dataset):
    """
    PyTorch Dataset for Indonesian license plate OCR.
    
    Optimized for CRNN + CTC training:
    - Returns (image, target, input_length, target_length)
    - Supports imgH=64, imgW=200 standard dimensions
    - Handles CTC blank character (-1)
    """

    # Character vocabulary for Indonesian plates
    CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(CHARSET)}  # 0 reserved for CTC blank
    CHAR_TO_IDX[''] = 0  # CTC blank
    IDX_TO_CHAR = {i: c for c, i in CHAR_TO_IDX.items()}

    def __init__(
        self,
        csv_path: str,
        image_dir: str,
        img_height: int = 64,
        img_width: int = 200,
        transform: Optional[Callable] = None,
        charset: Optional[str] = None
    ):
        self.image_dir = image_dir
        self.img_height = img_height
        self.img_width = img_width
        self.transform = transform
        
        if charset:
            self.CHARSET = charset
            self.CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(self.CHARSET)}
            self.CHAR_TO_IDX[''] = 0
            self.IDX_TO_CHAR = {i: c for c, i in self.CHAR_TO_IDX.items()}

        # Load labels
        self.samples = []
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append({
                    'filename': row['filename'],
                    'plate_text': row['plate_text']
                })

        print(f"[PlateDataset] Loaded {len(self.samples)} samples from {csv_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        img_path = os.path.join(self.image_dir, sample['filename'])
        image = Image.open(img_path)
        
        # Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')
        
        # Resize to standard dimensions
        image = image.resize((self.img_width, self.img_height), Image.LANCZOS)
        
        # Apply optional transforms
        if self.transform:
            image = self.transform(image)
        else:
            # Default: convert to tensor and normalize
            image = torch.tensor(np.array(image), dtype=torch.float32).unsqueeze(0)
            image = (image / 255.0 - 0.5) / 0.5  # Normalize to [-1, 1]

        # Encode text to indices for CTC
        target = self.encode_text(sample['plate_text'])
        target_length = len(target)
        input_length = self.img_width // 4  # Typical CNN reduction factor

        return {
            'image': image,
            'target': torch.tensor(target, dtype=torch.long),
            'input_length': torch.tensor(input_length, dtype=torch.long),
            'target_length': torch.tensor(target_length, dtype=torch.long),
            'text': sample['plate_text'],
            'filename': sample['filename']
        }

    def encode_text(self, text: str) -> List[int]:
        """Encode text to character indices for CTC."""
        indices = []
        for char in text:
            if char in self.CHAR_TO_IDX:
                indices.append(self.CHAR_TO_IDX[char])
            else:
                # Unknown character -> use blank
                indices.append(0)
        return indices

    def decode_indices(self, indices: List[int]) -> str:
        """Decode CTC output indices back to text."""
        chars = []
        prev = -1
        for idx in indices:
            if idx != 0 and idx != prev:  # Skip blanks and repeats
                if idx in self.IDX_TO_CHAR:
                    chars.append(self.IDX_TO_CHAR[idx])
            prev = idx
        return ''.join(chars)

    @staticmethod
    def collate_fn(batch):
        """Custom collate for variable length sequences (CTC requirement)."""
        images = torch.stack([item['image'] for item in batch])
        texts = [item['text'] for item in batch]
        filenames = [item['filename'] for item in batch]
        
        # Pad targets
        targets = [item['target'] for item in batch]
        target_lengths = [item['target_length'] for item in batch]
        
        max_len = max(t.size(0) for t in targets)
        padded_targets = torch.zeros(len(batch), max_len, dtype=torch.long)
        for i, t in enumerate(targets):
            padded_targets[i, :t.size(0)] = t
        
        input_lengths = torch.tensor([item['input_length'] for item in batch])
        
        return {
            'images': images,
            'targets': padded_targets,
            'input_lengths': input_lengths,
            'target_lengths': torch.stack(target_lengths),
            'texts': texts,
            'filenames': filenames
        }


def create_dataloaders(
    train_csv: str,
    val_csv: str,
    train_dir: str,
    val_dir: str,
    batch_size: int = 32,
    num_workers: int = 4
):
    """Create PyTorch DataLoaders for CRNN training."""
    train_dataset = PlateDataset(train_csv, train_dir)
    val_dataset = PlateDataset(val_csv, val_dir)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=PlateDataset.collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=PlateDataset.collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader, train_dataset