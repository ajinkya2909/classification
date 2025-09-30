#!/usr/bin/env python3
"""
Main entry point for the Chest X-ray Classification project.

This script provides a unified interface for training, testing, and inference
operations with proper argument parsing and configuration management.
"""

import argparse
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.config import Config
from src.train import main as train_main
from src.test import main as test_main
from src.inference import main as inference_main
from src.utils import setup_logging


def setup_project():
    """Setup project directories and basic configuration."""
    Config.create_directories()
    print("✅ Project directories created successfully!")
    
    print("\n📁 Project Structure:")
    print(f"├── Data Directory: {Config.DATA_DIR}")
    print(f"├── Models Directory: {Config.MODELS_DIR}")
    print(f"├── Logs Directory: {Config.LOGS_DIR}")
    print(f"└── Results Directory: {Config.RESULTS_DIR}")
    
    print("\n📋 Next Steps:")
    print("1. Organize your chest X-ray data in the data/ directory")
    print("2. Update configuration in src/config.py if needed")
    print("3. Run training: python main.py train")
    print("4. Evaluate model: python main.py test --checkpoint models/best_model.pth")
    print("5. Make predictions: python main.py inference --model models/best_model.pth --image path/to/xray.jpg")


def train_command(args):
    """Handle training command."""
    print("🚀 Starting training...")
    print(f"Model: {Config.MODEL_NAME}")
    print(f"Epochs: {Config.NUM_EPOCHS}")
    print(f"Batch Size: {Config.BATCH_SIZE}")
    print(f"Learning Rate: {Config.LEARNING_RATE}")
    
    train_main(args)


def test_command(args):
    """Handle testing command."""
    print("📊 Starting evaluation...")
    if not args.checkpoint:
        # Try to find the best model
        best_model_path = Config.MODELS_DIR / "best_model.pth"
        if best_model_path.exists():
            args.checkpoint = str(best_model_path)
            print(f"Using best model: {args.checkpoint}")
        else:
            print("❌ Error: No checkpoint specified and no best_model.pth found!")
            print("Please specify a checkpoint with --checkpoint")
            return
    
    test_main(args)


def inference_command(args):
    """Handle inference command."""
    print("🔍 Starting inference...")
    if not args.model:
        # Try to find the best model
        best_model_path = Config.MODELS_DIR / "best_model.pth"
        if best_model_path.exists():
            args.model = str(best_model_path)
            print(f"Using best model: {args.model}")
        else:
            print("❌ Error: No model specified and no best_model.pth found!")
            print("Please specify a model with --model")
            return
    
    inference_main()


def main():
    """Main function with command parsing."""
    parser = argparse.ArgumentParser(
        description="Chest X-ray Classification with PyTorch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Setup project
  python main.py setup
  
  # Train model
  python main.py train
  
  # Evaluate model
  python main.py test --checkpoint models/best_model.pth
  
  # Single image prediction
  python main.py inference --model models/best_model.pth --image data/test/NORMAL/image.jpg
  
  # Batch prediction
  python main.py inference --model models/best_model.pth --directory data/test --output results/predictions.csv
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Setup command
    setup_parser = subparsers.add_parser('setup', help='Setup project directories')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--config', type=str, help='Path to config file')
    train_parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Evaluate the model')
    test_parser.add_argument('--checkpoint', type=str, help='Path to model checkpoint')
    test_parser.add_argument('--test_dir', type=str, default=str(Config.TEST_DIR),
                           help='Path to test data directory')
    test_parser.add_argument('--save_dir', type=str, default=str(Config.RESULTS_DIR / 'evaluation'),
                           help='Directory to save results')
    test_parser.add_argument('--batch_size', type=int, default=Config.BATCH_SIZE,
                           help='Batch size for evaluation')
    
    # Inference command
    inference_parser = subparsers.add_parser('inference', help='Run inference on new images')
    inference_parser.add_argument('--model', type=str, help='Path to trained model checkpoint')
    inference_parser.add_argument('--image', type=str, help='Path to single image for prediction')
    inference_parser.add_argument('--directory', type=str, help='Directory containing images for batch prediction')
    inference_parser.add_argument('--output', type=str, help='Output CSV file for batch predictions')
    inference_parser.add_argument('--visualize', type=str, help='Path to save visualization for single image')
    inference_parser.add_argument('--confidence_threshold', type=float, default=0.8,
                                 help='Confidence threshold for uncertain predictions')
    inference_parser.add_argument('--batch_size', type=int, default=32,
                                 help='Batch size for batch prediction')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Setup logging
    logger = setup_logging()
    
    # Execute command
    try:
        if args.command == 'setup':
            setup_project()
        elif args.command == 'train':
            train_command(args)
        elif args.command == 'test':
            test_command(args)
        elif args.command == 'inference':
            inference_command(args)
        else:
            parser.print_help()
    
    except KeyboardInterrupt:
        print("\n⚠️ Operation cancelled by user")
    except Exception as e:
        logger.error(f"Error during {args.command}: {e}")
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
