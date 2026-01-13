"""
Data models for the Brain Tumor Detection system.

This module contains dataclasses that represent the core data structures
used throughout the application for handling images, predictions, and model configuration.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from PIL import Image
import numpy as np


@dataclass
class ImageData:
    """Represents an uploaded MRI image with metadata and validation."""
    
    image: Image.Image
    filename: str
    size: Tuple[int, int]
    format: str
    upload_time: datetime
    
    def is_valid(self) -> bool:
        """
        Check if image meets validation criteria.
        
        Returns:
            bool: True if image is valid for processing, False otherwise
        """
        # Check format is supported
        if self.format.lower() not in ['jpg', 'jpeg', 'png']:
            return False
            
        # Check minimum size requirements
        if self.size[0] < 100 or self.size[1] < 100:
            return False
            
        # Check image mode is supported (RGB or grayscale)
        if self.image.mode not in ['RGB', 'L']:
            return False
            
        return True
    
    def get_file_size_mb(self) -> float:
        """
        Get the approximate file size in megabytes.
        
        Returns:
            float: File size in MB
        """
        # Estimate size based on dimensions and mode
        channels = 3 if self.image.mode == 'RGB' else 1
        size_bytes = self.size[0] * self.size[1] * channels
        return size_bytes / (1024 * 1024)


@dataclass
class PredictionResult:
    """Represents classification results from the CNN model."""
    
    predictions: Dict[str, float]  # {class_name: confidence_score}
    top_prediction: str
    top_confidence: float
    processing_time: float
    timestamp: datetime
    
    @property
    def sorted_predictions(self) -> List[Tuple[str, float]]:
        """
        Get predictions sorted by confidence score in descending order.
        
        Returns:
            List[Tuple[str, float]]: List of (class_name, confidence) tuples
        """
        return sorted(self.predictions.items(), key=lambda x: x[1], reverse=True)
    
    def get_confidence_percentage(self, class_name: str) -> float:
        """
        Get confidence score as percentage for a specific class.
        
        Args:
            class_name: Name of the tumor class
            
        Returns:
            float: Confidence score as percentage (0-100)
        """
        return self.predictions.get(class_name, 0.0) * 100
    
    def is_high_confidence(self, threshold: float = 0.8) -> bool:
        """
        Check if the top prediction has high confidence.
        
        Args:
            threshold: Minimum confidence threshold (default 0.8)
            
        Returns:
            bool: True if top prediction exceeds threshold
        """
        return self.top_confidence >= threshold


@dataclass
class ModelConfig:
    """Configuration parameters for the CNN model."""
    
    input_shape: Tuple[int, int, int] = (224, 224, 3)
    num_classes: int = 4
    class_names: List[str] = field(default_factory=lambda: [
        'glioma', 'meningioma', 'notumor', 'pituitary'
    ])
    model_path: str = 'models/brain_tumor_cnn.h5'
    preprocessing_params: Dict[str, Any] = field(default_factory=lambda: {
        'rescale': 1.0/255.0,
        'target_size': (224, 224)
    })
    
    def validate_config(self) -> bool:
        """
        Validate the model configuration parameters.
        
        Returns:
            bool: True if configuration is valid, False otherwise
        """
        # Check input shape is valid
        if len(self.input_shape) != 3:
            return False
            
        # Check number of classes matches class names
        if self.num_classes != len(self.class_names):
            return False
            
        # Check target size matches input shape
        target_size = self.preprocessing_params.get('target_size', (224, 224))
        if target_size != self.input_shape[:2]:
            return False
            
        return True
    
    def get_class_index(self, class_name: str) -> Optional[int]:
        """
        Get the index of a class name in the class_names list.
        
        Args:
            class_name: Name of the class to find
            
        Returns:
            Optional[int]: Index of the class, or None if not found
        """
        try:
            return self.class_names.index(class_name)
        except ValueError:
            return None
    
    def get_class_name(self, index: int) -> Optional[str]:
        """
        Get the class name for a given index.
        
        Args:
            index: Index of the class
            
        Returns:
            Optional[str]: Class name, or None if index is invalid
        """
        if 0 <= index < len(self.class_names):
            return self.class_names[index]
        return None