"""
Model Loader with Streamlit Caching for Brain Tumor Detection.

This module implements the ModelLoader class with Streamlit cache decorators
for efficient model loading and caching, along with proper error handling.
"""

import streamlit as st
import tensorflow as tf
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import time

from src.models import ModelConfig
from src.error_handler import ErrorHandler
from config.app_config import MODEL_CONFIG


class ModelLoader:
    """
    Utility class for loading and caching CNN models with Streamlit integration.
    
    This class provides static methods for loading models with Streamlit's
    caching mechanism to improve performance and handle model initialization
    and error cases gracefully.
    """
    
    @staticmethod
    @st.cache_resource
    def load_model(model_path: str, 
                   validate_architecture: bool = True) -> Optional[tf.keras.Model]:
        """
        Load and cache a CNN model using Streamlit's cache decorator.
        
        This method is cached by Streamlit, meaning the model will only be loaded
        once per session and reused for subsequent calls with the same parameters.
        
        Args:
            model_path: Path to the saved model file
            validate_architecture: Whether to validate model architecture
            
        Returns:
            Optional[tf.keras.Model]: Loaded model, or None if loading fails
        """
        logger = logging.getLogger(__name__)
        
        try:
            start_time = time.time()
            
            # Check if model file exists
            if not Path(model_path).exists():
                logger.error(f"Model file not found: {model_path}")
                st.error(f"Model file not found: {model_path}")
                return None
            
            # Load the model
            logger.info(f"Loading model from {model_path}")
            model = tf.keras.models.load_model(model_path)
            
            # Validate architecture if requested
            if validate_architecture:
                if not ModelLoader._validate_model_architecture(model):
                    logger.error("Model architecture validation failed")
                    st.error("Loaded model has incompatible architecture")
                    return None
            
            load_time = time.time() - start_time
            logger.info(f"Model loaded successfully in {load_time:.2f} seconds")
            
            # Display success message in Streamlit
            st.success(f"Model loaded successfully ({load_time:.2f}s)")
            
            return model
            
        except Exception as e:
            error_msg = ErrorHandler.handle_prediction_error(e)
            logger.error(f"Failed to load model: {error_msg}")
            st.error(f"Failed to load model: {error_msg}")
            return None
    
    @staticmethod
    @st.cache_resource
    def load_model_with_config(model_config: ModelConfig = None) -> Optional[tf.keras.Model]:
        """
        Load model using configuration object with caching.
        
        Args:
            model_config: Model configuration object. If None, uses default config.
            
        Returns:
            Optional[tf.keras.Model]: Loaded model, or None if loading fails
        """
        if model_config is None:
            model_config = ModelConfig()
        
        return ModelLoader.load_model(
            model_path=model_config.model_path,
            validate_architecture=True
        )
    
    @staticmethod
    def _validate_model_architecture(model: tf.keras.Model) -> bool:
        """
        Validate that the model has the expected architecture.
        
        Args:
            model: The model to validate
            
        Returns:
            bool: True if architecture is valid, False otherwise
        """
        try:
            # Check input shape (skip batch dimension)
            expected_input_shape = MODEL_CONFIG.INPUT_SHAPE
            actual_input_shape = model.input_shape[1:]
            if actual_input_shape != expected_input_shape:
                logging.getLogger(__name__).error(
                    f"Input shape mismatch. Expected: {expected_input_shape}, "
                    f"Got: {actual_input_shape}"
                )
                return False
            
            # Check output shape
            expected_classes = MODEL_CONFIG.NUM_CLASSES
            actual_classes = model.output_shape[-1]
            if actual_classes != expected_classes:
                logging.getLogger(__name__).error(
                    f"Output classes mismatch. Expected: {expected_classes}, "
                    f"Got: {actual_classes}"
                )
                return False
            
            # Check that model is compiled (has optimizer)
            if not hasattr(model, 'optimizer') or model.optimizer is None:
                logging.getLogger(__name__).warning(
                    "Model is not compiled, but architecture is valid"
                )
            
            return True
            
        except Exception as e:
            logging.getLogger(__name__).error(f"Model validation failed: {e}")
            return False
    
    @staticmethod
    @st.cache_data
    def get_model_info(model_path: str) -> Dict[str, Any]:
        """
        Get cached information about a model file.
        
        Args:
            model_path: Path to the model file
            
        Returns:
            Dict[str, Any]: Model information including file size, modification time, etc.
        """
        try:
            model_file = Path(model_path)
            
            if not model_file.exists():
                return {
                    'exists': False,
                    'error': 'Model file not found'
                }
            
            stat = model_file.stat()
            
            return {
                'exists': True,
                'file_size_mb': stat.st_size / (1024 * 1024),
                'modified_time': stat.st_mtime,
                'file_path': str(model_file.absolute()),
                'file_name': model_file.name
            }
            
        except Exception as e:
            return {
                'exists': False,
                'error': str(e)
            }
    
    @staticmethod
    def clear_model_cache() -> None:
        """
        Clear the Streamlit cache for model loading.
        
        This forces models to be reloaded on the next call to load_model().
        Useful when the model file has been updated.
        """
        # Clear the specific cached functions
        ModelLoader.load_model.clear()
        ModelLoader.load_model_with_config.clear()
        ModelLoader.get_model_info.clear()
        
        logging.getLogger(__name__).info("Model cache cleared")
        st.success("Model cache cleared successfully")
    
    @staticmethod
    def initialize_model_with_fallback(primary_path: str, 
                                     fallback_paths: list = None) -> Optional[tf.keras.Model]:
        """
        Initialize model with fallback options if primary path fails.
        
        Args:
            primary_path: Primary model file path to try first
            fallback_paths: List of fallback paths to try if primary fails
            
        Returns:
            Optional[tf.keras.Model]: Loaded model, or None if all paths fail
        """
        logger = logging.getLogger(__name__)
        
        # Try primary path first
        model = ModelLoader.load_model(primary_path)
        if model is not None:
            return model
        
        # Try fallback paths
        if fallback_paths:
            for fallback_path in fallback_paths:
                logger.info(f"Trying fallback model path: {fallback_path}")
                model = ModelLoader.load_model(fallback_path)
                if model is not None:
                    st.warning(f"Using fallback model from: {fallback_path}")
                    return model
        
        # All paths failed
        logger.error("All model loading attempts failed")
        st.error("Could not load model from any available path")
        return None
    
    @staticmethod
    def display_model_status(model: Optional[tf.keras.Model], 
                           model_path: str) -> None:
        """
        Display model loading status in Streamlit interface.
        
        Args:
            model: The loaded model (or None if loading failed)
            model_path: Path that was used for loading
        """
        if model is not None:
            # Model loaded successfully
            st.success("✅ Model loaded and ready for predictions")
            
            # Display model info
            model_info = ModelLoader.get_model_info(model_path)
            if model_info.get('exists', False):
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Model Size", f"{model_info['file_size_mb']:.1f} MB")
                with col2:
                    st.metric("Parameters", f"{model.count_params():,}")
            
        else:
            # Model loading failed
            st.error("❌ Model loading failed")
            st.info("Please check that the model file exists and is valid")
            
            # Provide troubleshooting info
            with st.expander("Troubleshooting"):
                st.write("**Common issues:**")
                st.write("- Model file not found at specified path")
                st.write("- Model file is corrupted or incompatible")
                st.write("- Insufficient memory to load model")
                st.write("- TensorFlow version compatibility issues")


# Convenience function for easy model loading in Streamlit apps
def get_cached_model(model_path: str = None) -> Optional[tf.keras.Model]:
    """
    Convenience function to get a cached model instance.
    
    Args:
        model_path: Path to model file. If None, uses default from config.
        
    Returns:
        Optional[tf.keras.Model]: Cached model instance
    """
    if model_path is None:
        model_path = MODEL_CONFIG.MODEL_PATH
    
    return ModelLoader.load_model(model_path)