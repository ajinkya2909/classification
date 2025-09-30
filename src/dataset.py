"""
Dataset module for chest X-ray classification.

This module contains dataset classes and data loading utilities
for chest X-ray images with proper preprocessing and augmentation.
"""

import os
from typing import Optional, Tuple, Callable, List
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd

from .config import Config


class ChestXrayDataset(Dataset):
    """
    Custom dataset class for chest X-ray images.
    
    This dataset supports loading images from directory structure or CSV file
    with proper preprocessing and augmentation.
    """
    
    def __init__(
        self,
        data_dir: str,
        transform: Optional[Callable] = None,
        csv_file: Optional[str] = None
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Path to the directory containing images
            transform: Optional transform to be applied on images
            csv_file: Optional CSV file with image paths and labels
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples = []
        
        if csv_file:
            self._load_from_csv(csv_file)
        else:
            self._load_from_directory()
    
    def _load_from_directory(self) -> None:
        """Load samples from directory structure (class folders)."""
        class_dirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
        
        for class_idx, class_dir in enumerate(class_dirs):
            class_name = class_dir.name
            image_files = list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg"))
            
            for image_path in image_files:
                self.samples.append((str(image_path), class_idx, class_name))
    
    def _load_from_csv(self, csv_file: str) -> None:
        """Load samples from CSV file."""
        df = pd.read_csv(csv_file)
        for _, row in df.iterrows():
            image_path = os.path.join(self.data_dir, row['image_path'])
            label = row['label']
            class_name = row.get('class_name', str(label))
            self.samples.append((image_path, label, class_name))
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (image, label)
        """
        image_path, label, _ = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Error loading image {image_path}: {e}")
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self) -> dict:
        """Get the distribution of classes in the dataset."""
        class_counts = {}
        for _, label, class_name in self.samples:
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        return class_counts


def get_transforms(is_training: bool = True) -> transforms.Compose:
    """
    Get image transforms for training or validation.
    
    Args:
        is_training: Whether to apply training augmentations
        
    Returns:
        Composed transforms
    """
    if is_training:
        transform_list = [
            transforms.Resize(Config.IMAGE_SIZE),
            transforms.RandomRotation(Config.ROTATION_DEGREES),
            transforms.ColorJitter(
                brightness=Config.BRIGHTNESS,
                contrast=Config.CONTRAST
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ]
    else:
        transform_list = [
            transforms.Resize(Config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ]
    
    return transforms.Compose(transform_list)


def create_data_loaders(
    train_dir: str,
    val_dir: str,
    test_dir: Optional[str] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        train_dir: Path to training data directory
        val_dir: Path to validation data directory
        test_dir: Optional path to test data directory
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    batch_size = batch_size or Config.BATCH_SIZE
    num_workers = num_workers or Config.NUM_WORKERS
    
    # Create datasets
    train_dataset = ChestXrayDataset(
        train_dir,
        transform=get_transforms(is_training=True)
    )
    
    val_dataset = ChestXrayDataset(
        val_dir,
        transform=get_transforms(is_training=False)
    )
    
    test_dataset = None
    if test_dir and os.path.exists(test_dir):
        test_dataset = ChestXrayDataset(
            test_dir,
            transform=get_transforms(is_training=False)
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = None
    if test_dataset:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return train_loader, val_loader, test_loader


def get_class_weights(data_dir: str) -> torch.Tensor:
    """
    Calculate class weights for handling class imbalance.
    
    Args:
        data_dir: Path to data directory
        
    Returns:
        Tensor of class weights
    """
    dataset = ChestXrayDataset(data_dir)
    class_distribution = dataset.get_class_distribution()
    
    total_samples = sum(class_distribution.values())
    num_classes = len(class_distribution)
    
    weights = []
    for class_name in sorted(class_distribution.keys()):
        weight = total_samples / (num_classes * class_distribution[class_name])
        weights.append(weight)
    
    return torch.FloatTensor(weights)
