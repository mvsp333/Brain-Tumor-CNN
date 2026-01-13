"""
Example script demonstrating how to use the training pipeline for brain tumor detection.

This script shows how to:
1. Set up the training pipeline
2. Train a model with the provided data
3. Evaluate the model performance
4. Save the trained model

Usage:
    python examples/training_example.py
"""

import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from training_pipeline import TrainingPipeline, train_brain_tumor_model
import config.app_config as app_config


def main():
    """Main function to demonstrate training pipeline usage."""
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    logger.info("Starting Brain Tumor Detection Training Example")
    
    # Check if training data exists
    training_data_dir = app_config.PROJECT_ROOT / "Training"
    if not training_data_dir.exists():
        logger.error(f"Training data directory not found: {training_data_dir}")
        logger.info("Please ensure the Training directory exists with subdirectories:")
        logger.info("  - Training/glioma/")
        logger.info("  - Training/meningioma/")
        logger.info("  - Training/notumor/")
        logger.info("  - Training/pituitary/")
        return
    
    try:
        # Example 1: Using the convenience function (recommended for simple use cases)
        logger.info("=== Example 1: Using convenience function ===")
        
        results = train_brain_tumor_model(
            data_dir=str(training_data_dir),
            epochs=5,  # Small number for demo purposes
            validation_split=0.2
        )
        
        logger.info("Training completed successfully!")
        logger.info(f"Final accuracy: {results['final_accuracy']:.4f}")
        logger.info(f"Model saved to: {results['model_path']}")
        logger.info(f"Results directory: {results['results_directory']}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        
        # Example 2: Using the TrainingPipeline class directly (for more control)
        logger.info("=== Example 2: Using TrainingPipeline class ===")
        
        try:
            # Create pipeline with custom configuration
            model_config = {
                'epochs': 3,  # Very small for demo
                'learning_rate': 0.001,
                'patience': 5
            }
            
            pipeline = TrainingPipeline(
                data_dir=str(training_data_dir),
                model_config=model_config
            )
            
            # Verify data structure first
            class_counts = pipeline.data_loader.verify_data_structure()
            logger.info(f"Data structure verified. Class counts: {class_counts}")
            
            # Run training with custom settings
            results = pipeline.run_complete_training(
                validation_split=0.25,  # Use 25% for validation
                use_class_weights=True  # Handle class imbalance
            )
            
            # Get training summary
            summary = pipeline.get_training_summary()
            logger.info("Training Summary:")
            logger.info(f"  Status: {summary['status']}")
            logger.info(f"  Accuracy: {summary['accuracy']:.4f}")
            logger.info(f"  Loss: {summary['loss']:.4f}")
            
            # Show per-class performance
            logger.info("Per-class Performance:")
            for class_name, metrics in summary['class_performance'].items():
                logger.info(f"  {class_name}:")
                logger.info(f"    Precision: {metrics['precision']:.3f}")
                logger.info(f"    Recall: {metrics['recall']:.3f}")
                logger.info(f"    F1-Score: {metrics['f1_score']:.3f}")
            
        except Exception as e:
            logger.error(f"Pipeline training failed: {e}")


def demonstrate_data_loading():
    """Demonstrate data loading capabilities without training."""
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("=== Demonstrating Data Loading ===")
    
    training_data_dir = app_config.PROJECT_ROOT / "Training"
    if not training_data_dir.exists():
        logger.error(f"Training data directory not found: {training_data_dir}")
        return
    
    try:
        from training_pipeline import TrainingDataLoader
        
        # Create data loader
        data_loader = TrainingDataLoader(str(training_data_dir))
        
        # Verify data structure
        class_counts = data_loader.verify_data_structure()
        logger.info(f"Class counts: {class_counts}")
        
        # Calculate class weights
        class_weights = data_loader.get_class_weights()
        logger.info(f"Class weights: {class_weights}")
        
        # Create data generators
        train_gen, val_gen = data_loader.create_data_generators(validation_split=0.2)
        logger.info(f"Training samples: {train_gen.samples}")
        logger.info(f"Validation samples: {val_gen.samples}")
        logger.info(f"Batch size: {train_gen.batch_size}")
        
        # Show class indices
        logger.info(f"Class indices: {train_gen.class_indices}")
        
    except Exception as e:
        logger.error(f"Data loading demonstration failed: {e}")


if __name__ == "__main__":
    # Choose which example to run
    import argparse
    
    parser = argparse.ArgumentParser(description="Brain Tumor Detection Training Examples")
    parser.add_argument(
        "--demo", 
        choices=["full", "data"], 
        default="data",
        help="Choose demo type: 'full' for complete training, 'data' for data loading only"
    )
    
    args = parser.parse_args()
    
    if args.demo == "full":
        main()
    else:
        demonstrate_data_loading()