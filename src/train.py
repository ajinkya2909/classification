"""
Training script for chest X-ray classification.

This script handles the complete training pipeline including data loading,
model training, validation, and checkpoint saving with proper logging.
"""

import os
import argparse
from typing import Dict, Any, Tuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm

from .config import Config
from .dataset import create_data_loaders, get_class_weights
from .model import create_model
from .utils import (
    set_seed, setup_logging, MetricsCalculator, EarlyStopping,
    AverageMeter, plot_training_history, save_results
)


class Trainer:
    """
    Main trainer class for chest X-ray classification.
    
    Handles training loop, validation, checkpoint saving, and logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: optim.lr_scheduler._LRScheduler = None,
        device: str = "cpu",
        logger = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            logger: Logger instance
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.logger = logger or setup_logging()
        
        # Metrics
        self.train_metrics = MetricsCalculator(Config.NUM_CLASSES, Config.CLASS_NAMES)
        self.val_metrics = MetricsCalculator(Config.NUM_CLASSES, Config.CLASS_NAMES)
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=Config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_accuracy': [],
            'val_accuracy': [],
            'learning_rates': []
        }
        
        # Best metrics
        self.best_val_accuracy = 0.0
        self.best_epoch = 0
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        self.train_metrics.reset()
        
        train_loss = AverageMeter()
        
        # Progress bar
        pbar = tqdm(
            self.train_loader,
            desc=f'Epoch {epoch+1}/{Config.NUM_EPOCHS} [Train]',
            leave=False
        )
        
        for batch_idx, (data, targets) in enumerate(pbar):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(data)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            # Update metrics
            train_loss.update(loss.item(), data.size(0))
            
            # Get predictions
            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            self.train_metrics.update(predictions, targets, probabilities)
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{train_loss.avg:.4f}',
                'LR': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
            })
        
        # Compute epoch metrics
        epoch_metrics = self.train_metrics.compute_metrics()
        epoch_metrics['loss'] = train_loss.avg
        
        return epoch_metrics
    
    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        self.val_metrics.reset()
        
        val_loss = AverageMeter()
        
        # Progress bar
        pbar = tqdm(
            self.val_loader,
            desc=f'Epoch {epoch+1}/{Config.NUM_EPOCHS} [Val]',
            leave=False
        )
        
        with torch.no_grad():
            for data, targets in pbar:
                data, targets = data.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                loss = self.criterion(outputs, targets)
                
                # Update metrics
                val_loss.update(loss.item(), data.size(0))
                
                # Get predictions
                probabilities = F.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                
                self.val_metrics.update(predictions, targets, probabilities)
                
                # Update progress bar
                pbar.set_postfix({'Loss': f'{val_loss.avg:.4f}'})
        
        # Compute epoch metrics
        epoch_metrics = self.val_metrics.compute_metrics()
        epoch_metrics['loss'] = val_loss.avg
        
        return epoch_metrics
    
    def save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
        filename: str = None
    ) -> None:
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch
            metrics: Current metrics
            is_best: Whether this is the best model so far
            filename: Optional custom filename
        """
        if filename is None:
            filename = f'checkpoint_epoch_{epoch+1}.pth'
        
        checkpoint_path = Config.MODELS_DIR / filename
        
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_accuracy': self.best_val_accuracy,
            'current_metrics': metrics,
            'training_history': self.history,
            'model_config': {
                'num_classes': Config.NUM_CLASSES,
                'model_name': Config.MODEL_NAME,
                'pretrained': Config.PRETRAINED
            }
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = Config.MODELS_DIR / 'best_model.pth'
            torch.save(checkpoint, best_path)
            self.logger.info(f'New best model saved with accuracy: {metrics["accuracy"]:.4f}')
        
        self.logger.info(f'Checkpoint saved: {checkpoint_path}')
    
    def train(self) -> Dict[str, Any]:
        """
        Main training loop.
        
        Returns:
            Training results and history
        """
        self.logger.info('Starting training...')
        self.logger.info(f'Device: {self.device}')
        self.logger.info(f'Model: {Config.MODEL_NAME}')
        self.logger.info(f'Number of parameters: {sum(p.numel() for p in self.model.parameters()):,}')
        
        for epoch in range(Config.NUM_EPOCHS):
            # Training phase
            train_metrics = self.train_epoch(epoch)
            
            # Validation phase
            val_metrics = self.validate_epoch(epoch)
            
            # Update learning rate
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_accuracy'].append(train_metrics['accuracy'])
            self.history['val_accuracy'].append(val_metrics['accuracy'])
            self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            
            # Check for best model
            is_best = val_metrics['accuracy'] > self.best_val_accuracy
            if is_best:
                self.best_val_accuracy = val_metrics['accuracy']
                self.best_epoch = epoch
            
            # Log metrics
            self.logger.info(
                f'Epoch {epoch+1}/{Config.NUM_EPOCHS} - '
                f'Train Loss: {train_metrics["loss"]:.4f}, '
                f'Train Acc: {train_metrics["accuracy"]:.4f}, '
                f'Val Loss: {val_metrics["loss"]:.4f}, '
                f'Val Acc: {val_metrics["accuracy"]:.4f}, '
                f'LR: {self.optimizer.param_groups[0]["lr"]:.6f}'
            )
            
            # Save checkpoint
            if (epoch + 1) % Config.CHECKPOINT_EVERY == 0 or is_best:
                self.save_checkpoint(epoch, val_metrics, is_best)
            
            # Early stopping
            if self.early_stopping(val_metrics['accuracy'], self.model):
                self.logger.info(f'Early stopping triggered at epoch {epoch+1}')
                break
        
        # Final results
        results = {
            'best_epoch': self.best_epoch + 1,
            'best_val_accuracy': self.best_val_accuracy,
            'final_train_accuracy': self.history['train_accuracy'][-1],
            'final_val_accuracy': self.history['val_accuracy'][-1],
            'training_history': self.history,
            'total_epochs': len(self.history['train_loss'])
        }
        
        self.logger.info(f'Training completed!')
        self.logger.info(f'Best validation accuracy: {self.best_val_accuracy:.4f} at epoch {self.best_epoch + 1}')
        
        return results


def setup_criterion(class_weights: torch.Tensor = None) -> nn.Module:
    """
    Setup loss function with optional class weights.
    
    Args:
        class_weights: Optional class weights for handling imbalance
        
    Returns:
        Loss function
    """
    if class_weights is not None:
        return nn.CrossEntropyLoss(weight=class_weights)
    else:
        return nn.CrossEntropyLoss()


def setup_optimizer(model: nn.Module) -> optim.Optimizer:
    """
    Setup optimizer.
    
    Args:
        model: Model to optimize
        
    Returns:
        Optimizer
    """
    return optim.AdamW(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )


def setup_scheduler(optimizer: optim.Optimizer) -> optim.lr_scheduler._LRScheduler:
    """
    Setup learning rate scheduler.
    
    Args:
        optimizer: Optimizer to schedule
        
    Returns:
        Learning rate scheduler
    """
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )


def main(args: argparse.Namespace = None) -> None:
    """
    Main training function.
    
    Args:
        args: Command line arguments
    """
    # Set seed for reproducibility
    set_seed(Config.SEED)
    
    # Create directories
    Config.create_directories()
    
    # Setup logging
    log_file = Config.LOGS_DIR / 'training.log'
    logger = setup_logging(str(log_file))
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    
    # Create data loaders
    logger.info('Creating data loaders...')
    train_loader, val_loader, _ = create_data_loaders(
        train_dir=str(Config.TRAIN_DIR),
        val_dir=str(Config.VAL_DIR),
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS
    )
    
    logger.info(f'Training samples: {len(train_loader.dataset)}')
    logger.info(f'Validation samples: {len(val_loader.dataset)}')
    
    # Calculate class weights for handling imbalance
    class_weights = get_class_weights(str(Config.TRAIN_DIR)).to(device)
    logger.info(f'Class weights: {class_weights}')
    
    # Create model
    logger.info('Creating model...')
    model = create_model(
        model_name=Config.MODEL_NAME,
        num_classes=Config.NUM_CLASSES,
        pretrained=Config.PRETRAINED
    )
    
    # Setup training components
    criterion = setup_criterion(class_weights)
    optimizer = setup_optimizer(model)
    scheduler = setup_scheduler(optimizer)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        logger=logger
    )
    
    # Train model
    results = trainer.train()
    
    # Save results
    results_path = Config.RESULTS_DIR / 'training_results.json'
    save_results(results, str(results_path))
    
    # Plot training history
    plot_path = Config.RESULTS_DIR / 'training_history.png'
    plot_training_history(results['training_history'], str(plot_path))
    
    logger.info('Training completed successfully!')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train chest X-ray classifier')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    main(args)
