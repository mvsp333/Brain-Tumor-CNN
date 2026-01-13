"""
Training Pipeline for Brain Tumor Detection CNN Model.

This module implements the complete training pipeline including data loading,
preprocessing, augmentation, model training, and evaluation for the brain tumor
classification system.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Any
import logging
from datetime import datetime
import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from src.cnn_model import create_compiled_model, save_model
from src.image_processor import ImageProcessor
from src.error_handler import ErrorHandler, ErrorType
from config.app_config import MODEL_CONFIG, APP_CONFIG, PROJECT_ROOT


class TrainingDataLoader:
    """
    Handles loading and preprocessing of training data from directory structure.
    
    Expects data to be organized as:
    Training/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
    """
    
    def __init__(self, data_dir: str = None, error_handler: Optional[ErrorHandler] = None):
        """
        Initialize the training data loader.
        
        Args:
            data_dir: Path to training data directory
            error_handler: Optional error handler for centralized error management
        """
        self.data_dir = Path(data_dir) if data_dir else PROJECT_ROOT / "Training"
        self.error_handler = error_handler or ErrorHandler()
        self.logger = logging.getLogger(__name__)
        
        # Configuration
        self.input_shape = MODEL_CONFIG.INPUT_SHAPE
        self.class_names = MODEL_CONFIG.CLASS_NAMES
        self.batch_size = 32
        self.validation_split = 0.2
        
        # Verify data directory exists
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Training data directory not found: {self.data_dir}")
    
    def verify_data_structure(self) -> Dict[str, int]:
        """
        Verify the training data directory structure and count images.
        
        Returns:
            Dict[str, int]: Dictionary mapping class names to image counts
            
        Raises:
            ValueError: If data structure is invalid
        """
        try:
            class_counts = {}
            
            for class_name in self.class_names:
                class_dir = self.data_dir / class_name
                
                if not class_dir.exists():
                    raise ValueError(f"Missing class directory: {class_dir}")
                
                # Count image files
                image_files = []
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    image_files.extend(class_dir.glob(ext))
                    image_files.extend(class_dir.glob(ext.upper()))
                
                class_counts[class_name] = len(image_files)
                
                if class_counts[class_name] == 0:
                    raise ValueError(f"No images found in class directory: {class_dir}")
            
            self.logger.info(f"Data structure verified. Class counts: {class_counts}")
            return class_counts
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"data_dir": str(self.data_dir)})
            raise
    
    def create_data_generators(self, validation_split: float = None) -> Tuple[tf.keras.preprocessing.image.DirectoryIterator, 
                                                                            tf.keras.preprocessing.image.DirectoryIterator]:
        """
        Create training and validation data generators with augmentation.
        
        Args:
            validation_split: Fraction of data to use for validation (default: 0.2)
            
        Returns:
            Tuple[DirectoryIterator, DirectoryIterator]: Training and validation generators
        """
        try:
            if validation_split is None:
                validation_split = self.validation_split
            
            # Training data generator with augmentation
            train_datagen = ImageDataGenerator(
                rescale=1.0/255.0,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                fill_mode='nearest',
                validation_split=validation_split
            )
            
            # Validation data generator (no augmentation, only rescaling)
            validation_datagen = ImageDataGenerator(
                rescale=1.0/255.0,
                validation_split=validation_split
            )
            
            # Create training generator
            train_generator = train_datagen.flow_from_directory(
                self.data_dir,
                target_size=self.input_shape[:2],
                batch_size=self.batch_size,
                class_mode='categorical',
                subset='training',
                shuffle=True,
                seed=42
            )
            
            # Create validation generator
            validation_generator = validation_datagen.flow_from_directory(
                self.data_dir,
                target_size=self.input_shape[:2],
                batch_size=self.batch_size,
                class_mode='categorical',
                subset='validation',
                shuffle=False,
                seed=42
            )
            
            self.logger.info(f"Created data generators - Training: {train_generator.samples} samples, "
                           f"Validation: {validation_generator.samples} samples")
            
            return train_generator, validation_generator
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.PROCESSING_ERROR, {"stage": "create_data_generators"})
            raise
    
    def get_class_weights(self) -> Dict[int, float]:
        """
        Calculate class weights to handle class imbalance.
        
        Returns:
            Dict[int, float]: Dictionary mapping class indices to weights
        """
        try:
            class_counts = self.verify_data_structure()
            total_samples = sum(class_counts.values())
            
            class_weights = {}
            for i, class_name in enumerate(self.class_names):
                class_weight = total_samples / (len(self.class_names) * class_counts[class_name])
                class_weights[i] = class_weight
            
            self.logger.info(f"Calculated class weights: {class_weights}")
            return class_weights
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.PROCESSING_ERROR, {"stage": "calculate_class_weights"})
            raise


class ModelTrainer:
    """
    Handles model training, evaluation, and saving with comprehensive monitoring.
    """
    
    def __init__(self, model_config: Optional[Dict] = None, error_handler: Optional[ErrorHandler] = None):
        """
        Initialize the model trainer.
        
        Args:
            model_config: Optional model configuration overrides
            error_handler: Optional error handler for centralized error management
        """
        self.error_handler = error_handler or ErrorHandler()
        self.logger = logging.getLogger(__name__)
        
        # Configuration
        self.input_shape = MODEL_CONFIG.INPUT_SHAPE
        self.num_classes = MODEL_CONFIG.NUM_CLASSES
        self.class_names = MODEL_CONFIG.CLASS_NAMES
        
        # Training parameters
        self.epochs = model_config.get('epochs', 50) if model_config else 50
        self.learning_rate = model_config.get('learning_rate', 0.001) if model_config else 0.001
        self.patience = model_config.get('patience', 10) if model_config else 10
        
        # Initialize model
        self.model = None
        self.history = None
        
        # Create models directory
        self.models_dir = PROJECT_ROOT / "models"
        self.models_dir.mkdir(exist_ok=True)
    
    def create_model(self) -> tf.keras.Model:
        """
        Create and compile the CNN model for training.
        
        Returns:
            tf.keras.Model: Compiled model ready for training
        """
        try:
            self.model = create_compiled_model(
                input_shape=self.input_shape,
                num_classes=self.num_classes,
                learning_rate=self.learning_rate
            )
            
            self.logger.info("Model created and compiled successfully")
            return self.model
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.MODEL_ERROR, {"stage": "model_creation"})
            raise
    
    def create_callbacks(self, model_name: str = "brain_tumor_cnn") -> List[tf.keras.callbacks.Callback]:
        """
        Create training callbacks for monitoring and model saving.
        
        Args:
            model_name: Base name for saved model files
            
        Returns:
            List[tf.keras.callbacks.Callback]: List of configured callbacks
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_path = self.models_dir / f"{model_name}_{timestamp}.h5"
            
            callbacks = [
                # Save best model based on validation accuracy
                ModelCheckpoint(
                    filepath=str(model_path),
                    monitor='val_accuracy',
                    save_best_only=True,
                    save_weights_only=False,
                    mode='max',
                    verbose=1
                ),
                
                # Early stopping to prevent overfitting
                EarlyStopping(
                    monitor='val_accuracy',
                    patience=self.patience,
                    restore_best_weights=True,
                    verbose=1
                ),
                
                # Reduce learning rate on plateau
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-7,
                    verbose=1
                )
            ]
            
            self.logger.info(f"Created callbacks with model path: {model_path}")
            return callbacks
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.PROCESSING_ERROR, {"stage": "create_callbacks"})
            raise
    
    def train_model(self, train_generator, validation_generator, 
                   class_weights: Optional[Dict] = None) -> tf.keras.callbacks.History:
        """
        Train the CNN model with progress monitoring.
        
        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            class_weights: Optional class weights for handling imbalance
            
        Returns:
            tf.keras.callbacks.History: Training history object
        """
        try:
            if self.model is None:
                self.create_model()
            
            # Create callbacks
            callbacks = self.create_callbacks()
            
            # Calculate steps per epoch
            steps_per_epoch = train_generator.samples // train_generator.batch_size
            validation_steps = validation_generator.samples // validation_generator.batch_size
            
            self.logger.info(f"Starting training for {self.epochs} epochs")
            self.logger.info(f"Steps per epoch: {steps_per_epoch}, Validation steps: {validation_steps}")
            
            # Train the model
            self.history = self.model.fit(
                train_generator,
                steps_per_epoch=steps_per_epoch,
                epochs=self.epochs,
                validation_data=validation_generator,
                validation_steps=validation_steps,
                class_weight=class_weights,
                callbacks=callbacks,
                verbose=1
            )
            
            self.logger.info("Model training completed successfully")
            return self.history
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.MODEL_ERROR, {"stage": "model_training"})
            raise
    
    def evaluate_model(self, validation_generator) -> Dict[str, Any]:
        """
        Evaluate the trained model and generate comprehensive metrics.
        
        Args:
            validation_generator: Validation data generator
            
        Returns:
            Dict[str, Any]: Dictionary containing evaluation metrics
        """
        try:
            if self.model is None:
                raise ValueError("Model must be trained before evaluation")
            
            self.logger.info("Starting model evaluation")
            
            # Get predictions
            validation_generator.reset()
            predictions = self.model.predict(validation_generator, verbose=1)
            predicted_classes = np.argmax(predictions, axis=1)
            
            # Get true labels
            true_classes = validation_generator.classes
            
            # Calculate basic metrics
            test_loss, test_accuracy = self.model.evaluate(validation_generator, verbose=0)
            
            # Generate classification report
            class_report = classification_report(
                true_classes, 
                predicted_classes, 
                target_names=self.class_names,
                output_dict=True
            )
            
            # Generate confusion matrix
            conf_matrix = confusion_matrix(true_classes, predicted_classes)
            
            # Compile evaluation results
            evaluation_results = {
                'test_loss': float(test_loss),
                'test_accuracy': float(test_accuracy),
                'classification_report': class_report,
                'confusion_matrix': conf_matrix.tolist(),
                'class_names': self.class_names,
                'total_samples': len(true_classes),
                'evaluation_timestamp': datetime.now().isoformat()
            }
            
            self.logger.info(f"Model evaluation completed - Accuracy: {test_accuracy:.4f}")
            return evaluation_results
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.MODEL_ERROR, {"stage": "model_evaluation"})
            raise
    
    def save_training_results(self, evaluation_results: Dict[str, Any], 
                            model_name: str = "brain_tumor_cnn") -> str:
        """
        Save training history and evaluation results to files.
        
        Args:
            evaluation_results: Results from model evaluation
            model_name: Base name for result files
            
        Returns:
            str: Path to saved results directory
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_dir = self.models_dir / f"{model_name}_results_{timestamp}"
            results_dir.mkdir(exist_ok=True)
            
            # Save evaluation results as JSON
            results_file = results_dir / "evaluation_results.json"
            with open(results_file, 'w') as f:
                json.dump(evaluation_results, f, indent=2)
            
            # Save training history if available
            if self.history is not None:
                history_file = results_dir / "training_history.json"
                history_dict = {
                    'history': self.history.history,
                    'epochs': len(self.history.history['loss']),
                    'params': self.history.params
                }
                with open(history_file, 'w') as f:
                    json.dump(history_dict, f, indent=2)
                
                # Create training plots
                self._create_training_plots(results_dir)
            
            # Create confusion matrix plot
            self._create_confusion_matrix_plot(evaluation_results, results_dir)
            
            self.logger.info(f"Training results saved to: {results_dir}")
            return str(results_dir)
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.PROCESSING_ERROR, {"stage": "save_results"})
            raise
    
    def _create_training_plots(self, results_dir: Path) -> None:
        """
        Create and save training history plots.
        
        Args:
            results_dir: Directory to save plots
        """
        try:
            if self.history is None:
                return
            
            # Create figure with subplots
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            # Plot training & validation accuracy
            ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
            ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
            ax1.set_title('Model Accuracy')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Accuracy')
            ax1.legend()
            ax1.grid(True)
            
            # Plot training & validation loss
            ax2.plot(self.history.history['loss'], label='Training Loss')
            ax2.plot(self.history.history['val_loss'], label='Validation Loss')
            ax2.set_title('Model Loss')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            plt.savefig(results_dir / "training_history.png", dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            self.logger.warning(f"Failed to create training plots: {e}")
    
    def _create_confusion_matrix_plot(self, evaluation_results: Dict[str, Any], results_dir: Path) -> None:
        """
        Create and save confusion matrix plot.
        
        Args:
            evaluation_results: Results containing confusion matrix
            results_dir: Directory to save plot
        """
        try:
            conf_matrix = np.array(evaluation_results['confusion_matrix'])
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                conf_matrix, 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                xticklabels=self.class_names,
                yticklabels=self.class_names
            )
            plt.title('Confusion Matrix')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.tight_layout()
            plt.savefig(results_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            self.logger.warning(f"Failed to create confusion matrix plot: {e}")


class TrainingPipeline:
    """
    Complete training pipeline that orchestrates data loading, model training, and evaluation.
    """
    
    def __init__(self, data_dir: str = None, model_config: Optional[Dict] = None):
        """
        Initialize the complete training pipeline.
        
        Args:
            data_dir: Path to training data directory
            model_config: Optional model configuration overrides
        """
        self.error_handler = ErrorHandler()
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.data_loader = TrainingDataLoader(data_dir, self.error_handler)
        self.trainer = ModelTrainer(model_config, self.error_handler)
        
        # Pipeline state
        self.is_trained = False
        self.evaluation_results = None
    
    def run_complete_training(self, validation_split: float = 0.2, 
                            use_class_weights: bool = True) -> Dict[str, Any]:
        """
        Run the complete training pipeline from data loading to model evaluation.
        
        Args:
            validation_split: Fraction of data to use for validation
            use_class_weights: Whether to use class weights for handling imbalance
            
        Returns:
            Dict[str, Any]: Complete training results including metrics and paths
        """
        try:
            self.logger.info("Starting complete training pipeline")
            
            # Step 1: Verify data structure
            class_counts = self.data_loader.verify_data_structure()
            
            # Step 2: Create data generators
            train_gen, val_gen = self.data_loader.create_data_generators(validation_split)
            
            # Step 3: Calculate class weights if requested
            class_weights = None
            if use_class_weights:
                class_weights = self.data_loader.get_class_weights()
            
            # Step 4: Create and train model
            self.trainer.create_model()
            training_history = self.trainer.train_model(train_gen, val_gen, class_weights)
            
            # Step 5: Evaluate model
            self.evaluation_results = self.trainer.evaluate_model(val_gen)
            
            # Step 6: Save results
            results_dir = self.trainer.save_training_results(self.evaluation_results)
            
            # Step 7: Save final model
            final_model_path = self.trainer.models_dir / "brain_tumor_cnn_final.h5"
            save_model(self.trainer.model, str(final_model_path))
            
            self.is_trained = True
            
            # Compile final results
            final_results = {
                'training_completed': True,
                'model_path': str(final_model_path),
                'results_directory': results_dir,
                'class_counts': class_counts,
                'validation_split': validation_split,
                'final_accuracy': self.evaluation_results['test_accuracy'],
                'total_epochs': len(training_history.history['loss']),
                'class_weights_used': use_class_weights,
                'evaluation_results': self.evaluation_results
            }
            
            self.logger.info(f"Training pipeline completed successfully. Final accuracy: {final_results['final_accuracy']:.4f}")
            return final_results
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.MODEL_ERROR, {"stage": "complete_training_pipeline"})
            raise
    
    def get_training_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the training results.
        
        Returns:
            Dict[str, Any]: Training summary with key metrics
        """
        if not self.is_trained or self.evaluation_results is None:
            return {"status": "not_trained", "message": "Model has not been trained yet"}
        
        summary = {
            "status": "trained",
            "accuracy": self.evaluation_results['test_accuracy'],
            "loss": self.evaluation_results['test_loss'],
            "class_performance": {},
            "total_samples": self.evaluation_results['total_samples']
        }
        
        # Extract per-class performance
        class_report = self.evaluation_results['classification_report']
        for class_name in self.trainer.class_names:
            if class_name in class_report:
                summary["class_performance"][class_name] = {
                    "precision": class_report[class_name]['precision'],
                    "recall": class_report[class_name]['recall'],
                    "f1_score": class_report[class_name]['f1-score']
                }
        
        return summary


def train_brain_tumor_model(data_dir: str = None, epochs: int = 50, 
                          validation_split: float = 0.2) -> Dict[str, Any]:
    """
    Convenience function to train a brain tumor detection model.
    
    Args:
        data_dir: Path to training data directory
        epochs: Number of training epochs
        validation_split: Fraction of data for validation
        
    Returns:
        Dict[str, Any]: Training results
    """
    model_config = {'epochs': epochs}
    pipeline = TrainingPipeline(data_dir, model_config)
    return pipeline.run_complete_training(validation_split)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    try:
        results = train_brain_tumor_model(epochs=10, validation_split=0.2)
        print("Training completed successfully!")
        print(f"Final accuracy: {results['final_accuracy']:.4f}")
        print(f"Model saved to: {results['model_path']}")
    except Exception as e:
        print(f"Training failed: {e}")