"""
Testing and evaluation script for chest X-ray classification.

This script handles model evaluation on test data with comprehensive metrics,
visualizations, and detailed analysis of model performance.
"""

import os
import argparse
from typing import Dict, Any, List, Tuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from .config import Config
from .dataset import create_data_loaders, ChestXrayDataset, get_transforms
from .model import create_model, load_model_checkpoint
from .utils import (
    setup_logging, MetricsCalculator, plot_confusion_matrix,
    plot_roc_curve, save_results, set_seed
)


class ModelEvaluator:
    """
    Model evaluation class for comprehensive testing.
    
    Handles model evaluation with detailed metrics, visualizations,
    and error analysis.
    """
    
    def __init__(
        self,
        model: nn.Module,
        test_loader,
        device: str = "cpu",
        logger = None
    ):
        """
        Initialize evaluator.
        
        Args:
            model: Trained PyTorch model
            test_loader: Test data loader
            device: Device to run evaluation on
            logger: Logger instance
        """
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.logger = logger or setup_logging()
        
        # Metrics calculator
        self.metrics_calculator = MetricsCalculator(
            Config.NUM_CLASSES,
            Config.CLASS_NAMES
        )
    
    def evaluate(self) -> Dict[str, Any]:
        """
        Evaluate model on test data.
        
        Returns:
            Dictionary containing evaluation results
        """
        self.logger.info('Starting model evaluation...')
        
        self.model.eval()
        self.metrics_calculator.reset()
        
        all_predictions = []
        all_targets = []
        all_probabilities = []
        all_image_paths = []
        
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc='Evaluating')
            
            for batch_idx, (data, targets) in enumerate(pbar):
                data, targets = data.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                loss = criterion(outputs, targets)
                total_loss += loss.item()
                
                # Get predictions and probabilities
                probabilities = F.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                
                # Store results
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                
                # Update metrics
                self.metrics_calculator.update(predictions, targets, probabilities)
                
                # Update progress bar
                current_acc = np.mean(np.array(all_predictions) == np.array(all_targets))
                pbar.set_postfix({
                    'Accuracy': f'{current_acc:.4f}',
                    'Loss': f'{total_loss/(batch_idx+1):.4f}'
                })
        
        # Compute final metrics
        metrics = self.metrics_calculator.compute_metrics()
        metrics['test_loss'] = total_loss / len(self.test_loader)
        
        # Get confusion matrix
        confusion_matrix = self.metrics_calculator.get_confusion_matrix()
        
        # Get classification report
        classification_report = self.metrics_calculator.get_classification_report()
        
        # Prepare results
        results = {
            'metrics': metrics,
            'confusion_matrix': confusion_matrix,
            'classification_report': classification_report,
            'predictions': np.array(all_predictions),
            'targets': np.array(all_targets),
            'probabilities': np.array(all_probabilities),
            'num_samples': len(all_predictions)
        }
        
        # Log results
        self.logger.info('Evaluation completed!')
        self.logger.info(f'Test Accuracy: {metrics["accuracy"]:.4f}')
        self.logger.info(f'Test Loss: {metrics["test_loss"]:.4f}')
        self.logger.info(f'F1 Score (Macro): {metrics["f1_macro"]:.4f}')
        
        if 'auc' in metrics:
            self.logger.info(f'AUC: {metrics["auc"]:.4f}')
        
        self.logger.info('\nDetailed Classification Report:')
        self.logger.info(classification_report)
        
        return results
    
    def analyze_errors(
        self,
        results: Dict[str, Any],
        dataset: ChestXrayDataset,
        save_dir: str = None
    ) -> Dict[str, Any]:
        """
        Analyze prediction errors in detail.
        
        Args:
            results: Evaluation results
            dataset: Test dataset for accessing images
            save_dir: Directory to save error analysis
            
        Returns:
            Error analysis results
        """
        predictions = results['predictions']
        targets = results['targets']
        probabilities = results['probabilities']
        
        # Find misclassified samples
        misclassified_indices = np.where(predictions != targets)[0]
        
        error_analysis = {
            'total_errors': len(misclassified_indices),
            'error_rate': len(misclassified_indices) / len(predictions),
            'errors_by_class': {},
            'confusion_pairs': {}
        }
        
        # Analyze errors by true class
        for class_idx, class_name in enumerate(Config.CLASS_NAMES):
            class_mask = targets == class_idx
            class_errors = np.sum((predictions != targets) & class_mask)
            class_total = np.sum(class_mask)
            
            error_analysis['errors_by_class'][class_name] = {
                'errors': int(class_errors),
                'total': int(class_total),
                'error_rate': float(class_errors / class_total) if class_total > 0 else 0.0
            }
        
        # Analyze confusion pairs
        for i, true_class in enumerate(Config.CLASS_NAMES):
            for j, pred_class in enumerate(Config.CLASS_NAMES):
                if i != j:
                    confusion_count = np.sum((targets == i) & (predictions == j))
                    if confusion_count > 0:
                        pair_name = f'{true_class}_predicted_as_{pred_class}'
                        error_analysis['confusion_pairs'][pair_name] = int(confusion_count)
        
        # Find most confident wrong predictions
        misclassified_confidences = []
        for idx in misclassified_indices:
            pred_class = predictions[idx]
            confidence = probabilities[idx, pred_class]
            misclassified_confidences.append((idx, confidence, targets[idx], pred_class))
        
        # Sort by confidence (highest first)
        misclassified_confidences.sort(key=lambda x: x[1], reverse=True)
        
        # Store top confident wrong predictions
        top_confident_errors = []
        for idx, confidence, true_class, pred_class in misclassified_confidences[:10]:
            top_confident_errors.append({
                'sample_index': int(idx),
                'confidence': float(confidence),
                'true_class': Config.CLASS_NAMES[true_class],
                'predicted_class': Config.CLASS_NAMES[pred_class]
            })
        
        error_analysis['top_confident_errors'] = top_confident_errors
        
        self.logger.info(f'Error Analysis:')
        self.logger.info(f'Total errors: {error_analysis["total_errors"]} / {len(predictions)}')
        self.logger.info(f'Overall error rate: {error_analysis["error_rate"]:.4f}')
        
        for class_name, class_errors in error_analysis['errors_by_class'].items():
            self.logger.info(
                f'{class_name}: {class_errors["errors"]}/{class_errors["total"]} '
                f'(error rate: {class_errors["error_rate"]:.4f})'
            )
        
        return error_analysis
    
    def create_visualizations(
        self,
        results: Dict[str, Any],
        save_dir: str
    ) -> None:
        """
        Create evaluation visualizations.
        
        Args:
            results: Evaluation results
            save_dir: Directory to save visualizations
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Plot confusion matrix
        cm_path = os.path.join(save_dir, 'confusion_matrix.png')
        plot_confusion_matrix(
            results['confusion_matrix'],
            Config.CLASS_NAMES,
            save_path=cm_path,
            normalize=True
        )
        
        # Plot ROC curve if binary classification or probabilities available
        if len(Config.CLASS_NAMES) == 2 or results['probabilities'].shape[1] > 1:
            roc_path = os.path.join(save_dir, 'roc_curve.png')
            plot_roc_curve(
                results['targets'],
                results['probabilities'],
                Config.CLASS_NAMES,
                save_path=roc_path
            )
        
        self.logger.info(f'Visualizations saved to {save_dir}')


def evaluate_model_from_checkpoint(
    checkpoint_path: str,
    test_dir: str,
    save_dir: str = None
) -> Dict[str, Any]:
    """
    Evaluate model from saved checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        test_dir: Path to test data directory
        save_dir: Directory to save results
        
    Returns:
        Evaluation results
    """
    # Setup
    set_seed(Config.SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = setup_logging()
    
    # Load model
    logger.info(f'Loading model from {checkpoint_path}')
    checkpoint_data = load_model_checkpoint(checkpoint_path, device=device)
    model = checkpoint_data['model']
    
    logger.info(f'Model loaded from epoch {checkpoint_data["epoch"]}')
    logger.info(f'Best accuracy during training: {checkpoint_data.get("best_accuracy", "N/A")}')
    
    # Create test dataset and loader
    test_dataset = ChestXrayDataset(
        test_dir,
        transform=get_transforms(is_training=False)
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    logger.info(f'Test samples: {len(test_dataset)}')
    
    # Create evaluator
    evaluator = ModelEvaluator(model, test_loader, device, logger)
    
    # Evaluate model
    results = evaluator.evaluate()
    
    # Error analysis
    error_analysis = evaluator.analyze_errors(results, test_dataset)
    results['error_analysis'] = error_analysis
    
    # Create visualizations
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        evaluator.create_visualizations(results, save_dir)
        
        # Save detailed results
        results_path = os.path.join(save_dir, 'test_results.json')
        save_results(results, results_path)
        logger.info(f'Results saved to {results_path}')
    
    return results


def main(args: argparse.Namespace = None) -> None:
    """
    Main evaluation function.
    
    Args:
        args: Command line arguments
    """
    parser = argparse.ArgumentParser(description='Evaluate chest X-ray classifier')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--test_dir', type=str, default=str(Config.TEST_DIR),
                       help='Path to test data directory')
    parser.add_argument('--save_dir', type=str, default=str(Config.RESULTS_DIR / 'evaluation'),
                       help='Directory to save results')
    parser.add_argument('--batch_size', type=int, default=Config.BATCH_SIZE,
                       help='Batch size for evaluation')
    
    if args is None:
        args = parser.parse_args()
    
    # Create directories
    Config.create_directories()
    
    # Run evaluation
    results = evaluate_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        test_dir=args.test_dir,
        save_dir=args.save_dir
    )
    
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    print(f"Test Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"Test Loss: {results['metrics']['test_loss']:.4f}")
    print(f"F1 Score (Macro): {results['metrics']['f1_macro']:.4f}")
    print(f"F1 Score (Weighted): {results['metrics']['f1_weighted']:.4f}")
    
    if 'auc' in results['metrics']:
        print(f"AUC: {results['metrics']['auc']:.4f}")
    
    print(f"\nTotal Samples: {results['num_samples']}")
    print(f"Misclassified: {results['error_analysis']['total_errors']}")
    print(f"Error Rate: {results['error_analysis']['error_rate']:.4f}")
    print("="*50)


if __name__ == '__main__':
    main()
