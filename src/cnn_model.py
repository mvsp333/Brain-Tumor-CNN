"""
CNN Model Architecture for Brain Tumor Detection.

This module implements the custom CNN architecture optimized for medical image
classification, specifically for brain tumor detection from MRI scans.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, Optional
import numpy as np
from pathlib import Path

from config.app_config import MODEL_CONFIG


def create_cnn_model(input_shape: Tuple[int, int, int] = None, 
                     num_classes: int = None) -> tf.keras.Model:
    """
    Create custom CNN architecture for brain tumor classification.
    
    The architecture consists of 4 convolutional blocks with increasing filter sizes,
    batch normalization, dropout layers for regularization, and a classification head
    optimized for medical image analysis.
    
    Args:
        input_shape: Shape of input images (height, width, channels).
                    Defaults to MODEL_CONFIG.INPUT_SHAPE
        num_classes: Number of output classes. Defaults to MODEL_CONFIG.NUM_CLASSES
        
    Returns:
        tf.keras.Model: Compiled CNN model ready for training or inference
    """
    if input_shape is None:
        input_shape = MODEL_CONFIG.INPUT_SHAPE
    if num_classes is None:
        num_classes = MODEL_CONFIG.NUM_CLASSES
    
    model = tf.keras.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # Block 1: 32 filters
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Block 2: 64 filters
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Block 3: 128 filters
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Block 4: 256 filters
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Classification head
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def compile_model(model: tf.keras.Model, 
                  learning_rate: float = 0.001,
                  metrics: list = None) -> tf.keras.Model:
    """
    Compile the CNN model with appropriate optimizer and loss function.
    
    Args:
        model: The CNN model to compile
        learning_rate: Learning rate for the Adam optimizer
        metrics: List of metrics to track during training
        
    Returns:
        tf.keras.Model: Compiled model ready for training
    """
    if metrics is None:
        metrics = ['accuracy']  # Simplified metrics
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=metrics
    )
    
    return model


def create_compiled_model(input_shape: Tuple[int, int, int] = None,
                         num_classes: int = None,
                         learning_rate: float = 0.001) -> tf.keras.Model:
    """
    Create and compile a CNN model in one step.
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of output classes
        learning_rate: Learning rate for optimizer
        
    Returns:
        tf.keras.Model: Compiled CNN model ready for training
    """
    model = create_cnn_model(input_shape, num_classes)
    return compile_model(model, learning_rate)


def get_model_summary(model: tf.keras.Model) -> str:
    """
    Get a string representation of the model architecture.
    
    Args:
        model: The model to summarize
        
    Returns:
        str: Model summary as string
    """
    import io
    import contextlib
    
    f = io.StringIO()
    with contextlib.redirect_stdout(f):
        model.summary()
    return f.getvalue()


def save_model(model: tf.keras.Model, filepath: str) -> None:
    """
    Save the trained model to disk.
    
    Args:
        model: The trained model to save
        filepath: Path where to save the model
    """
    # Ensure directory exists
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    # Save the model
    model.save(filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath: str) -> Optional[tf.keras.Model]:
    """
    Load a trained model from disk.
    
    Args:
        filepath: Path to the saved model
        
    Returns:
        Optional[tf.keras.Model]: Loaded model, or None if loading fails
    """
    try:
        model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return model
    except Exception as e:
        print(f"Error loading model from {filepath}: {e}")
        return None


def validate_model_architecture(model: tf.keras.Model) -> bool:
    """
    Validate that the model has the expected architecture.
    
    Args:
        model: The model to validate
        
    Returns:
        bool: True if architecture is valid, False otherwise
    """
    try:
        # Check input shape
        expected_input_shape = MODEL_CONFIG.INPUT_SHAPE
        actual_input_shape = model.input_shape[1:]  # Skip batch dimension
        if actual_input_shape != expected_input_shape:
            return False
        
        # Check output shape
        expected_output_classes = MODEL_CONFIG.NUM_CLASSES
        actual_output_classes = model.output_shape[-1]
        if actual_output_classes != expected_output_classes:
            return False
        
        # Check that model is compiled
        if not hasattr(model, 'optimizer') or model.optimizer is None:
            return False
            
        return True
        
    except Exception:
        return False