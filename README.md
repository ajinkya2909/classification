# Chest X-ray Classification with PyTorch

A comprehensive deep learning project for chest X-ray classification using PyTorch, featuring training, testing, and inference capabilities with proper documentation and best coding practices.

## 🎯 Overview

This project implements a robust chest X-ray classification system using convolutional neural networks (CNNs) built with PyTorch. The system can classify chest X-ray images into different categories (e.g., Normal vs Pneumonia) with high accuracy and provides comprehensive evaluation metrics.

## ✨ Features

- **Multiple CNN Architectures**: Support for ResNet, DenseNet, EfficientNet
- **Advanced Model**: Attention mechanism for improved performance
- **Comprehensive Training**: Proper validation, early stopping, and checkpointing
- **Detailed Evaluation**: Extensive metrics, confusion matrices, ROC curves
- **Flexible Inference**: Single image and batch prediction capabilities
- **Data Augmentation**: Robust preprocessing and augmentation pipeline
- **Visualization**: Training history, confusion matrices, and prediction visualizations
- **Error Analysis**: Detailed analysis of misclassifications
- **Best Practices**: Proper logging, configuration management, and code organization

## 📁 Project Structure

```
XRay_Classification/
├── src/
│   ├── __init__.py          # Package initialization
│   ├── config.py            # Configuration settings
│   ├── dataset.py           # Dataset and data loading utilities
│   ├── model.py             # CNN model architectures
│   ├── train.py             # Training script
│   ├── test.py              # Testing and evaluation script
│   ├── inference.py         # Inference for new images
│   └── utils.py             # Utility functions and helpers
├── data/                    # Data directory (create this)
│   ├── train/              # Training data
│   ├── val/                # Validation data
│   └── test/               # Test data
├── models/                 # Saved model checkpoints
├── logs/                   # Training and evaluation logs
├── results/                # Results and visualizations
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd XRay_Classification

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation

Organize your chest X-ray data in the following structure:

```
data/
├── train/
│   ├── NORMAL/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   └── PNEUMONIA/
│       ├── image1.jpg
│       └── image2.jpg
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

### 3. Configuration

Edit `src/config.py` to adjust settings:

```python
# Model settings
MODEL_NAME = "resnet50"  # resnet18, resnet50, densenet121, efficientnet_b0
NUM_CLASSES = 2
IMAGE_SIZE = (224, 224)

# Training settings
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 50

# Data paths
DATA_DIR = Path("data")
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
```

### 4. Training

```bash
# Basic training
python -m src.train

# With custom arguments
python -m src.train --config custom_config.py
```

### 5. Testing

```bash
# Evaluate best model
python -m src.test --checkpoint models/best_model.pth

# Evaluate specific checkpoint
python -m src.test --checkpoint models/checkpoint_epoch_25.pth --save_dir results/evaluation
```

### 6. Inference

```bash
# Single image prediction
python -m src.inference --model models/best_model.pth --image path/to/xray.jpg --visualize results/prediction.png

# Batch prediction
python -m src.inference --model models/best_model.pth --directory path/to/images --output results/predictions.csv
```

## 📖 Detailed Usage

### Training

The training script supports comprehensive training with validation:

```python
from src.train import main
from src.config import Config

# Customize configuration
Config.MODEL_NAME = "resnet50"
Config.NUM_EPOCHS = 100
Config.BATCH_SIZE = 16

# Start training
main()
```

Features:
- **Early Stopping**: Prevents overfitting
- **Learning Rate Scheduling**: Adaptive learning rate
- **Checkpointing**: Regular model saving
- **Validation Monitoring**: Track validation metrics
- **Class Balancing**: Handle imbalanced datasets

### Model Architectures

Choose from multiple proven architectures:

```python
from src.model import create_model

# Standard models
model = create_model(model_name="resnet50", num_classes=2)
model = create_model(model_name="densenet121", num_classes=2)

# Advanced model with attention
model = create_model(model_name="resnet50", advanced=True)
```

### Evaluation

Comprehensive evaluation with detailed metrics:

```python
from src.test import evaluate_model_from_checkpoint

results = evaluate_model_from_checkpoint(
    checkpoint_path="models/best_model.pth",
    test_dir="data/test",
    save_dir="results/evaluation"
)
```

Provides:
- **Accuracy, Precision, Recall, F1-Score**
- **Confusion Matrix**
- **ROC Curves and AUC**
- **Per-class Performance**
- **Error Analysis**

### Inference

Flexible inference for production use:

```python
from src.inference import ChestXrayPredictor

# Initialize predictor
predictor = ChestXrayPredictor("models/best_model.pth")

# Single prediction
result = predictor.predict_single("image.jpg")
print(f"Prediction: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.3f}")

# Batch prediction
results = predictor.predict_batch(["img1.jpg", "img2.jpg"])
```

## 📊 Model Performance

### Metrics Tracked

- **Training & Validation Loss**
- **Accuracy (Overall and Per-class)**
- **Precision, Recall, F1-Score**
- **AUC-ROC**
- **Confusion Matrix**
- **Learning Rate Schedules**

### Visualizations

- Training history plots
- Confusion matrices
- ROC curves
- Prediction confidence visualizations
- Error analysis charts

## 🔧 Configuration

All settings are centralized in `src/config.py`:

### Model Configuration
```python
MODEL_NAME = "resnet50"          # Architecture choice
NUM_CLASSES = 2                  # Number of output classes
PRETRAINED = True                # Use ImageNet pretrained weights
DROPOUT_RATE = 0.5              # Regularization
```

### Training Configuration
```python
BATCH_SIZE = 32                  # Batch size
LEARNING_RATE = 0.001           # Initial learning rate
NUM_EPOCHS = 50                 # Maximum epochs
EARLY_STOPPING_PATIENCE = 10    # Early stopping patience
```

### Data Configuration
```python
IMAGE_SIZE = (224, 224)         # Input image size
ROTATION_DEGREES = 10           # Data augmentation
BRIGHTNESS = 0.2                # Brightness variation
CONTRAST = 0.2                  # Contrast variation
```

## 🏥 Medical AI Best Practices

### Data Handling
- **DICOM Support**: Easily extendable for DICOM files
- **Proper Preprocessing**: Standardized image preprocessing
- **Data Augmentation**: Medically appropriate augmentations
- **Class Balancing**: Handle dataset imbalances

### Model Reliability
- **Uncertainty Quantification**: Confidence thresholds
- **Error Analysis**: Detailed misclassification analysis
- **Cross-validation**: Robust validation strategies
- **Reproducibility**: Fixed seeds and deterministic training

### Compliance & Safety
- **Logging**: Comprehensive audit trails
- **Version Control**: Model versioning
- **Evaluation**: Rigorous testing protocols
- **Documentation**: Detailed documentation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Update documentation
6. Submit a pull request

## 📚 References

- **ResNet**: [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- **DenseNet**: [Densely Connected Convolutional Networks](https://arxiv.org/abs/1608.06993)
- **EfficientNet**: [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This software is for research and educational purposes only. It is not intended for clinical diagnosis or medical decision-making. Always consult with qualified healthcare professionals for medical advice.

## 🆘 Support

For questions, issues, or contributions:

1. Check the [Issues](../../issues) page
2. Create a new issue with detailed description
3. Provide sample code and error messages
4. Include system information and dependencies

## 📈 Performance Tips

### GPU Optimization
```python
# Enable mixed precision training
from torch.cuda.amp import GradScaler, autocast

# Use DataParallel for multiple GPUs
model = torch.nn.DataParallel(model)

# Optimize data loading
DataLoader(dataset, num_workers=4, pin_memory=True)
```

### Memory Optimization
```python
# Gradient accumulation for large effective batch sizes
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = model(batch) / accumulation_steps
    loss.backward()
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### Inference Optimization
```python
# Use torch.jit for faster inference
model = torch.jit.script(model)

# Enable inference mode
with torch.inference_mode():
    predictions = model(batch)
```

---

**Built with ❤️ for the medical AI community**
