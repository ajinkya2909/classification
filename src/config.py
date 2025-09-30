"""
Configuration module for chest X-ray classification project.

This module contains all configuration parameters for the project,
including paths, model parameters, training settings, etc.
"""

import os
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration class containing all project settings."""
    
    # Paths
    ROOT_DIR = Path(__file__).parent.parent
    DATA_DIR = ROOT_DIR / "data"
    MODELS_DIR = ROOT_DIR / "models"
    LOGS_DIR = ROOT_DIR / "logs"
    RESULTS_DIR = ROOT_DIR / "results"
    
    # Data paths
    TRAIN_DIR = DATA_DIR / "train"
    VAL_DIR = DATA_DIR / "val"
    TEST_DIR = DATA_DIR / "test"
    
    # Model parameters
    NUM_CLASSES = 2  # Normal vs Pneumonia (adjust based on your dataset)
    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    
    # Training parameters
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 50
    WEIGHT_DECAY = 1e-4
    EARLY_STOPPING_PATIENCE = 10
    
    # Model architecture
    MODEL_NAME = "resnet50"  # Options: resnet18, resnet50, densenet121, etc.
    PRETRAINED = True
    DROPOUT_RATE = 0.5
    
    # Training settings
    DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    SEED = 42
    
    # Augmentation parameters
    ROTATION_DEGREES = 10
    BRIGHTNESS = 0.2
    CONTRAST = 0.2
    
    # Checkpoint settings
    SAVE_BEST_MODEL = True
    CHECKPOINT_EVERY = 5  # Save checkpoint every N epochs
    
    # Class names (adjust based on your dataset)
    CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
    
    @classmethod
    def create_directories(cls) -> None:
        """Create necessary directories if they don't exist."""
        directories = [cls.DATA_DIR, cls.MODELS_DIR, cls.LOGS_DIR, cls.RESULTS_DIR]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_config_dict(cls) -> Dict[str, Any]:
        """Return configuration as dictionary for logging purposes."""
        return {
            "num_classes": cls.NUM_CLASSES,
            "image_size": cls.IMAGE_SIZE,
            "batch_size": cls.BATCH_SIZE,
            "learning_rate": cls.LEARNING_RATE,
            "num_epochs": cls.NUM_EPOCHS,
            "model_name": cls.MODEL_NAME,
            "pretrained": cls.PRETRAINED,
            "dropout_rate": cls.DROPOUT_RATE,
            "weight_decay": cls.WEIGHT_DECAY,
            "device": cls.DEVICE,
            "seed": cls.SEED
        }
