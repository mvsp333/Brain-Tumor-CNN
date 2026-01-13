"""
Classification Engine for Brain Tumor Detection.

This module implements the ClassificationEngine class that handles model loading,
caching, and prediction with confidence scores and performance monitoring.
"""

import time
import numpy as np
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional
import logging

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Try to import tensorflow, handle gracefully if not available
try:
    import tensorflow as tf
except ImportError:
    tf = None

from src.models import PredictionResult, ModelConfig
from src.error_handler import ErrorHandler

# Try to import config, use fallback if not available
try:
    from config.app_config import MODEL_CONFIG
except ImportError:
    # Fallback configuration
    class FallbackModelConfig:
        INPUT_SHAPE = (224, 224, 3)
        NUM_CLASSES = 4
        CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
        MODEL_PATH = 'models/brain_tumor_cnn.h5'
    
    MODEL_CONFIG = FallbackModelConfig()


class ClassificationEngine:
    """
    Engine for performing brain tumor classification using a trained CNN model.
    
    This class handles model loading, caching, prediction execution, and performance
    monitoring. It provides a clean interface for classifying MRI images and
    returning structured prediction results.
    """
    
    def __init__(self, model_path: str = None, model_config: ModelConfig = None):
        """
        Initialize the ClassificationEngine.
        
        Args:
            model_path: Path to the trained model file. If None, uses default from config.
            model_config: Model configuration object. If None, uses default config.
        """
        # Resolve model path relative to project root
        if model_path is None:
            # Get project root (parent of src directory)
            project_root = Path(__file__).parent.parent
            self.model_path = str(project_root / MODEL_CONFIG.MODEL_PATH)
        else:
            self.model_path = model_path
            
        self.model_config = model_config or ModelConfig()
        self.model: Optional[tf.keras.Model] = None
        self.is_loaded = False
        self.load_time: Optional[float] = None
        
        # Set up logging
        self.logger = logging.getLogger(__name__)
        
        # Performance tracking
        self.prediction_count = 0
        self.total_prediction_time = 0.0
        
    def load_model(self) -> bool:
        """
        Load the CNN model from the specified path.
        
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        try:
            start_time = time.time()
            
            # Check if model file exists
            if not Path(self.model_path).exists():
                self.logger.error(f"Model file not found: {self.model_path}")
                return False
            
            # Load the model
            self.model = tf.keras.models.load_model(self.model_path)
            
            # Validate model architecture
            if not self._validate_model():
                self.logger.error("Loaded model failed validation")
                self.model = None
                return False
            
            self.load_time = time.time() - start_time
            self.is_loaded = True
            
            self.logger.info(f"Model loaded successfully in {self.load_time:.2f} seconds")
            return True
            
        except Exception as e:
            error_msg = ErrorHandler.handle_prediction_error(e)
            self.logger.error(f"Failed to load model: {error_msg}")
            self.model = None
            self.is_loaded = False
            return False
    
    def _validate_model(self) -> bool:
        """
        Validate that the loaded model has the expected architecture.
        
        Returns:
            bool: True if model is valid, False otherwise
        """
        if self.model is None:
            return False
        
        try:
            # Check input shape (skip batch dimension)
            expected_input_shape = self.model_config.input_shape
            actual_input_shape = self.model.input_shape[1:]
            if actual_input_shape != expected_input_shape:
                self.logger.error(
                    f"Model input shape mismatch. Expected: {expected_input_shape}, "
                    f"Got: {actual_input_shape}"
                )
                return False
            
            # Check output shape
            expected_classes = self.model_config.num_classes
            actual_classes = self.model.output_shape[-1]
            if actual_classes != expected_classes:
                self.logger.error(
                    f"Model output classes mismatch. Expected: {expected_classes}, "
                    f"Got: {actual_classes}"
                )
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Model validation failed: {e}")
            return False
    
    def predict(self, processed_image: np.ndarray) -> Dict[str, float]:
        """
        Classify a preprocessed MRI image and return confidence scores.
        
        Args:
            processed_image: Preprocessed image array of shape (224, 224, 3)
            
        Returns:
            Dict[str, float]: Dictionary mapping class names to confidence scores
            
        Raises:
            RuntimeError: If model is not loaded or prediction fails
            ValueError: If input image has invalid shape
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Validate input shape
        expected_shape = self.model_config.input_shape
        if processed_image.shape != expected_shape:
            raise ValueError(
                f"Invalid input shape. Expected: {expected_shape}, "
                f"Got: {processed_image.shape}"
            )
        
        try:
            start_time = time.time()
            
            # Add batch dimension if needed
            if len(processed_image.shape) == 3:
                batch_input = np.expand_dims(processed_image, axis=0)
            else:
                batch_input = processed_image
            
            # Perform prediction
            predictions = self.model.predict(batch_input, verbose=0)
            
            # Extract single prediction if batch size is 1
            if predictions.shape[0] == 1:
                predictions = predictions[0]
            
            # Convert to confidence scores dictionary
            confidence_scores = {}
            for i, class_name in enumerate(self.model_config.class_names):
                confidence_scores[class_name] = float(predictions[i])
            
            # Update performance tracking
            prediction_time = time.time() - start_time
            self.prediction_count += 1
            self.total_prediction_time += prediction_time
            
            self.logger.debug(f"Prediction completed in {prediction_time:.3f} seconds")
            
            return confidence_scores
            
        except Exception as e:
            error_msg = ErrorHandler.handle_prediction_error(e)
            self.logger.error(f"Prediction failed: {error_msg}")
            raise RuntimeError(f"Prediction failed: {error_msg}")
    
    def get_top_prediction(self, predictions: Dict[str, float]) -> Tuple[str, float]:
        """
        Get the class with the highest confidence score.
        
        Args:
            predictions: Dictionary of class names to confidence scores
            
        Returns:
            Tuple[str, float]: (class_name, confidence_score) for top prediction
        """
        if not predictions:
            raise ValueError("Predictions dictionary is empty")
        
        top_class = max(predictions.items(), key=lambda x: x[1])
        return top_class
    
    def create_prediction_result(self, 
                               processed_image: np.ndarray,
                               include_timing: bool = True) -> PredictionResult:
        """
        Perform prediction and create a structured PredictionResult object.
        
        Args:
            processed_image: Preprocessed image array
            include_timing: Whether to include processing time in result
            
        Returns:
            PredictionResult: Structured prediction result with all metadata
        """
        from datetime import datetime
        
        start_time = time.time() if include_timing else None
        
        # Get predictions
        predictions = self.predict(processed_image)
        
        # Get top prediction
        top_class, top_confidence = self.get_top_prediction(predictions)
        
        # Calculate processing time
        processing_time = (time.time() - start_time) if include_timing else 0.0
        
        return PredictionResult(
            predictions=predictions,
            top_prediction=top_class,
            top_confidence=top_confidence,
            processing_time=processing_time,
            timestamp=datetime.now()
        )
    
    def get_performance_stats(self) -> Dict[str, float]:
        """
        Get performance statistics for the classification engine.
        
        Returns:
            Dict[str, float]: Performance metrics including average prediction time
        """
        avg_prediction_time = (
            self.total_prediction_time / self.prediction_count 
            if self.prediction_count > 0 else 0.0
        )
        
        return {
            'total_predictions': self.prediction_count,
            'total_prediction_time': self.total_prediction_time,
            'average_prediction_time': avg_prediction_time,
            'model_load_time': self.load_time or 0.0,
            'is_model_loaded': self.is_loaded
        }
    
    def reset_performance_stats(self) -> None:
        """Reset performance tracking counters."""
        self.prediction_count = 0
        self.total_prediction_time = 0.0
    
    def unload_model(self) -> None:
        """Unload the model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
        
        self.is_loaded = False
        self.logger.info("Model unloaded from memory")
    
    def __del__(self):
        """Cleanup when object is destroyed."""
        if hasattr(self, 'model') and self.model is not None:
            self.unload_model()