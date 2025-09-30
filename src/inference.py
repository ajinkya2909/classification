"""
Inference script for chest X-ray classification.

This script handles single image prediction and batch inference
with confidence scores and visualization capabilities.
"""

import os
import argparse
from typing import Dict, Any, List, Tuple, Optional, Union
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms

from .config import Config
from .model import load_model_checkpoint
from .dataset import get_transforms
from .utils import setup_logging, set_seed


class ChestXrayPredictor:
    """
    Predictor class for chest X-ray classification inference.
    
    Handles single image and batch prediction with confidence scores
    and visualization capabilities.
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        logger = None
    ):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run inference on
            logger: Logger instance
        """
        self.device = torch.device(device)
        self.logger = logger or setup_logging()
        
        # Load model
        self.logger.info(f'Loading model from {model_path}')
        checkpoint_data = load_model_checkpoint(model_path, device=self.device)
        self.model = checkpoint_data['model']
        self.model.eval()
        
        self.logger.info(f'Model loaded successfully from epoch {checkpoint_data["epoch"]}')
        
        # Get transforms
        self.transform = get_transforms(is_training=False)
        
        # Class names
        self.class_names = Config.CLASS_NAMES
        self.num_classes = Config.NUM_CLASSES
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Preprocess image for inference.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image tensor
        """
        try:
            # Load and convert image
            image = Image.open(image_path).convert('RGB')
            
            # Apply transforms
            image_tensor = self.transform(image)
            
            # Add batch dimension
            image_tensor = image_tensor.unsqueeze(0)
            
            return image_tensor
        
        except Exception as e:
            raise RuntimeError(f"Error preprocessing image {image_path}: {e}")
    
    def predict_single(
        self,
        image_path: str,
        return_probabilities: bool = True
    ) -> Dict[str, Any]:
        """
        Predict classification for a single image.
        
        Args:
            image_path: Path to image file
            return_probabilities: Whether to return class probabilities
            
        Returns:
            Dictionary containing prediction results
        """
        # Preprocess image
        image_tensor = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            
            # Get prediction
            predicted_class_idx = torch.argmax(outputs, dim=1).item()
            confidence = probabilities[0, predicted_class_idx].item()
            
            # Prepare results
            results = {
                'image_path': image_path,
                'predicted_class': self.class_names[predicted_class_idx],
                'predicted_class_idx': predicted_class_idx,
                'confidence': confidence
            }
            
            if return_probabilities:
                class_probabilities = {}
                for i, class_name in enumerate(self.class_names):
                    class_probabilities[class_name] = probabilities[0, i].item()
                results['class_probabilities'] = class_probabilities
        
        return results
    
    def predict_batch(
        self,
        image_paths: List[str],
        batch_size: int = 32
    ) -> List[Dict[str, Any]]:
        """
        Predict classifications for multiple images.
        
        Args:
            image_paths: List of image file paths
            batch_size: Batch size for processing
            
        Returns:
            List of prediction results
        """
        results = []
        
        # Process in batches
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_tensors = []
            valid_paths = []
            
            # Preprocess batch
            for path in batch_paths:
                try:
                    tensor = self.preprocess_image(path)
                    batch_tensors.append(tensor)
                    valid_paths.append(path)
                except Exception as e:
                    self.logger.warning(f"Skipping {path}: {e}")
                    continue
            
            if not batch_tensors:
                continue
            
            # Stack tensors
            batch_tensor = torch.cat(batch_tensors, dim=0).to(self.device)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probabilities = F.softmax(outputs, dim=1)
                
                # Process results
                for j, path in enumerate(valid_paths):
                    predicted_class_idx = torch.argmax(outputs[j]).item()
                    confidence = probabilities[j, predicted_class_idx].item()
                    
                    # Class probabilities
                    class_probabilities = {}
                    for k, class_name in enumerate(self.class_names):
                        class_probabilities[class_name] = probabilities[j, k].item()
                    
                    result = {
                        'image_path': path,
                        'predicted_class': self.class_names[predicted_class_idx],
                        'predicted_class_idx': predicted_class_idx,
                        'confidence': confidence,
                        'class_probabilities': class_probabilities
                    }
                    
                    results.append(result)
        
        return results
    
    def visualize_prediction(
        self,
        image_path: str,
        prediction_result: Dict[str, Any],
        save_path: str = None,
        show_probabilities: bool = True
    ) -> None:
        """
        Visualize prediction results.
        
        Args:
            image_path: Path to original image
            prediction_result: Prediction results from predict_single
            save_path: Optional path to save visualization
            show_probabilities: Whether to show probability bars
        """
        # Load original image
        image = Image.open(image_path).convert('RGB')
        
        if show_probabilities and 'class_probabilities' in prediction_result:
            # Create subplot layout
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Display image
            ax1.imshow(image)
            ax1.set_title(
                f'Predicted: {prediction_result["predicted_class"]}\n'
                f'Confidence: {prediction_result["confidence"]:.3f}',
                fontsize=12,
                fontweight='bold'
            )
            ax1.axis('off')
            
            # Display probabilities
            class_names = list(prediction_result['class_probabilities'].keys())
            probabilities = list(prediction_result['class_probabilities'].values())
            
            colors = ['green' if name == prediction_result['predicted_class'] else 'lightblue' 
                     for name in class_names]
            
            bars = ax2.barh(class_names, probabilities, color=colors)
            ax2.set_xlabel('Probability')
            ax2.set_title('Class Probabilities')
            ax2.set_xlim(0, 1)
            
            # Add probability values on bars
            for bar, prob in zip(bars, probabilities):
                ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{prob:.3f}', va='center')
        
        else:
            # Simple image display
            plt.figure(figsize=(8, 6))
            plt.imshow(image)
            plt.title(
                f'Predicted: {prediction_result["predicted_class"]}\n'
                f'Confidence: {prediction_result["confidence"]:.3f}',
                fontsize=14,
                fontweight='bold'
            )
            plt.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f'Visualization saved to {save_path}')
        
        plt.show()
    
    def predict_with_confidence_threshold(
        self,
        image_path: str,
        confidence_threshold: float = 0.8
    ) -> Dict[str, Any]:
        """
        Predict with confidence threshold for uncertain predictions.
        
        Args:
            image_path: Path to image file
            confidence_threshold: Minimum confidence for certain prediction
            
        Returns:
            Prediction results with uncertainty flag
        """
        result = self.predict_single(image_path)
        
        # Add uncertainty flag
        result['is_confident'] = result['confidence'] >= confidence_threshold
        result['uncertainty_level'] = 'low' if result['is_confident'] else 'high'
        
        if not result['is_confident']:
            self.logger.warning(
                f"Low confidence prediction for {image_path}: "
                f"{result['confidence']:.3f} < {confidence_threshold}"
            )
        
        return result


def predict_single_image(
    model_path: str,
    image_path: str,
    save_visualization: str = None,
    confidence_threshold: float = None
) -> Dict[str, Any]:
    """
    Predict classification for a single image.
    
    Args:
        model_path: Path to trained model
        image_path: Path to image to classify
        save_visualization: Optional path to save visualization
        confidence_threshold: Optional confidence threshold
        
    Returns:
        Prediction results
    """
    # Setup
    set_seed(Config.SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = setup_logging()
    
    # Create predictor
    predictor = ChestXrayPredictor(model_path, device, logger)
    
    # Make prediction
    if confidence_threshold:
        result = predictor.predict_with_confidence_threshold(
            image_path, confidence_threshold
        )
    else:
        result = predictor.predict_single(image_path)
    
    # Visualize if requested
    if save_visualization:
        predictor.visualize_prediction(image_path, result, save_visualization)
    
    # Log results
    logger.info(f"Prediction for {image_path}:")
    logger.info(f"Predicted class: {result['predicted_class']}")
    logger.info(f"Confidence: {result['confidence']:.4f}")
    
    if 'class_probabilities' in result:
        logger.info("Class probabilities:")
        for class_name, prob in result['class_probabilities'].items():
            logger.info(f"  {class_name}: {prob:.4f}")
    
    return result


def predict_directory(
    model_path: str,
    image_directory: str,
    output_file: str = None,
    batch_size: int = 32
) -> List[Dict[str, Any]]:
    """
    Predict classifications for all images in a directory.
    
    Args:
        model_path: Path to trained model
        image_directory: Directory containing images
        output_file: Optional CSV file to save results
        batch_size: Batch size for processing
        
    Returns:
        List of prediction results
    """
    # Setup
    set_seed(Config.SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = setup_logging()
    
    # Find image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_paths = []
    
    for root, dirs, files in os.walk(image_directory):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                image_paths.append(os.path.join(root, file))
    
    logger.info(f"Found {len(image_paths)} images in {image_directory}")
    
    if not image_paths:
        logger.warning("No images found!")
        return []
    
    # Create predictor
    predictor = ChestXrayPredictor(model_path, device, logger)
    
    # Make predictions
    results = predictor.predict_batch(image_paths, batch_size)
    
    # Save results to CSV if requested
    if output_file:
        import pandas as pd
        
        # Prepare data for CSV
        csv_data = []
        for result in results:
            row = {
                'image_path': result['image_path'],
                'predicted_class': result['predicted_class'],
                'confidence': result['confidence']
            }
            
            # Add individual class probabilities
            if 'class_probabilities' in result:
                for class_name, prob in result['class_probabilities'].items():
                    row[f'prob_{class_name}'] = prob
            
            csv_data.append(row)
        
        # Save to CSV
        df = pd.DataFrame(csv_data)
        df.to_csv(output_file, index=False)
        logger.info(f"Results saved to {output_file}")
    
    # Log summary
    class_counts = {}
    for result in results:
        pred_class = result['predicted_class']
        class_counts[pred_class] = class_counts.get(pred_class, 0) + 1
    
    logger.info("Prediction summary:")
    for class_name, count in class_counts.items():
        logger.info(f"  {class_name}: {count} images")
    
    return results


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Chest X-ray Classification Inference')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--image', type=str,
                       help='Path to single image for prediction')
    parser.add_argument('--directory', type=str,
                       help='Directory containing images for batch prediction')
    parser.add_argument('--output', type=str,
                       help='Output CSV file for batch predictions')
    parser.add_argument('--visualize', type=str,
                       help='Path to save visualization for single image')
    parser.add_argument('--confidence_threshold', type=float, default=0.8,
                       help='Confidence threshold for uncertain predictions')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for batch prediction')
    
    args = parser.parse_args()
    
    # Create directories
    Config.create_directories()
    
    if args.image:
        # Single image prediction
        result = predict_single_image(
            model_path=args.model,
            image_path=args.image,
            save_visualization=args.visualize,
            confidence_threshold=args.confidence_threshold
        )
        
        print("\n" + "="*50)
        print("PREDICTION RESULT")
        print("="*50)
        print(f"Image: {args.image}")
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.4f}")
        
        if 'is_confident' in result:
            print(f"Uncertainty Level: {result['uncertainty_level']}")
        
        if 'class_probabilities' in result:
            print("\nClass Probabilities:")
            for class_name, prob in result['class_probabilities'].items():
                print(f"  {class_name}: {prob:.4f}")
        print("="*50)
    
    elif args.directory:
        # Batch prediction
        results = predict_directory(
            model_path=args.model,
            image_directory=args.directory,
            output_file=args.output,
            batch_size=args.batch_size
        )
        
        print(f"\nProcessed {len(results)} images from {args.directory}")
        if args.output:
            print(f"Results saved to {args.output}")
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
