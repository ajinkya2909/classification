"""
Model architecture module for chest X-ray classification.

This module contains CNN model definitions optimized for medical image classification
with proper initialization and feature extraction capabilities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional, Dict, Any

from .config import Config


class ChestXrayClassifier(nn.Module):
    """
    CNN model for chest X-ray classification.
    
    Supports multiple backbone architectures with customizable classifier heads.
    """
    
    def __init__(
        self,
        num_classes: int = Config.NUM_CLASSES,
        model_name: str = Config.MODEL_NAME,
        pretrained: bool = Config.PRETRAINED,
        dropout_rate: float = Config.DROPOUT_RATE
    ):
        """
        Initialize the model.
        
        Args:
            num_classes: Number of output classes
            model_name: Name of the backbone model
            pretrained: Whether to use pretrained weights
            dropout_rate: Dropout rate for regularization
        """
        super(ChestXrayClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.model_name = model_name
        self.dropout_rate = dropout_rate
        
        # Load backbone model
        self.backbone = self._create_backbone(model_name, pretrained)
        
        # Get feature size
        self.feature_size = self._get_feature_size()
        
        # Create classifier head
        self.classifier = self._create_classifier_head()
        
        # Initialize weights
        self._initialize_weights()
    
    def _create_backbone(self, model_name: str, pretrained: bool) -> nn.Module:
        """Create the backbone CNN model."""
        if model_name == "resnet18":
            model = models.resnet18(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])  # Remove final FC layer
        elif model_name == "resnet50":
            model = models.resnet50(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])  # Remove final FC layer
        elif model_name == "densenet121":
            model = models.densenet121(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])  # Remove final classifier
        elif model_name == "efficientnet_b0":
            model = models.efficientnet_b0(pretrained=pretrained)
            model = nn.Sequential(*list(model.children())[:-1])  # Remove final classifier
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        return model
    
    def _get_feature_size(self) -> int:
        """Get the feature size of the backbone model."""
        if "resnet18" in self.model_name:
            return 512
        elif "resnet50" in self.model_name:
            return 2048
        elif "densenet121" in self.model_name:
            return 1024
        elif "efficientnet_b0" in self.model_name:
            return 1280
        else:
            # Dynamically compute feature size
            with torch.no_grad():
                dummy_input = torch.randn(1, 3, *Config.IMAGE_SIZE)
                features = self.backbone(dummy_input)
                return features.view(features.size(0), -1).size(1)
    
    def _create_classifier_head(self) -> nn.Module:
        """Create the classification head."""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.feature_size, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(self.dropout_rate),
            nn.Linear(256, self.num_classes)
        )
    
    def _initialize_weights(self) -> None:
        """Initialize weights for the classifier head."""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Extract features
        features = self.backbone(x)
        
        # Classification
        output = self.classifier(features)
        
        return output
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from the backbone model.
        
        Args:
            x: Input tensor
            
        Returns:
            Feature tensor
        """
        with torch.no_grad():
            features = self.backbone(x)
            features = F.adaptive_avg_pool2d(features, (1, 1))
            features = features.view(features.size(0), -1)
        return features
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information for logging."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model_name": self.model_name,
            "num_classes": self.num_classes,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "feature_size": self.feature_size,
            "dropout_rate": self.dropout_rate
        }


class AttentionBlock(nn.Module):
    """Attention mechanism for focusing on important regions."""
    
    def __init__(self, in_channels: int):
        super(AttentionBlock, self).__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention_weights = self.attention(x)
        return x * attention_weights


class AdvancedChestXrayClassifier(ChestXrayClassifier):
    """
    Advanced version with attention mechanism and additional regularization.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Add attention mechanism
        self.attention = AttentionBlock(self.feature_size if "densenet" not in self.model_name else 1024)
        
        # Enhanced classifier with more regularization
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.feature_size, 1024),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(1024),
            nn.Dropout(self.dropout_rate),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(self.dropout_rate),
            nn.Linear(256, self.num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with attention mechanism."""
        # Extract features
        features = self.backbone(x)
        
        # Apply attention if feature map is 2D
        if len(features.shape) == 4 and features.shape[2] > 1:
            features = self.attention(features)
        
        # Classification
        output = self.classifier(features)
        
        return output


def create_model(
    model_name: str = Config.MODEL_NAME,
    num_classes: int = Config.NUM_CLASSES,
    pretrained: bool = Config.PRETRAINED,
    advanced: bool = False
) -> nn.Module:
    """
    Factory function to create model instances.
    
    Args:
        model_name: Name of the backbone model
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        advanced: Whether to use advanced model with attention
        
    Returns:
        Model instance
    """
    if advanced:
        return AdvancedChestXrayClassifier(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=pretrained
        )
    else:
        return ChestXrayClassifier(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=pretrained
        )


def load_model_checkpoint(
    checkpoint_path: str,
    model: Optional[nn.Module] = None,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model instance to load weights into
        device: Device to load the model on
        
    Returns:
        Dictionary containing model and metadata
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if model is None:
        # Create model from checkpoint metadata
        model_config = checkpoint.get("model_config", {})
        model = create_model(**model_config)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    
    return {
        "model": model,
        "epoch": checkpoint.get("epoch", 0),
        "best_accuracy": checkpoint.get("best_accuracy", 0.0),
        "model_config": checkpoint.get("model_config", {}),
        "training_history": checkpoint.get("training_history", {})
    }
