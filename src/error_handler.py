"""
Error handling utilities for the Brain Tumor Detection system.

This module provides centralized error handling with user-friendly error messages
for common failure scenarios in image processing and model inference.
"""

import logging
from typing import Optional, Dict, Any
from enum import Enum


class ErrorType(Enum):
    """Enumeration of error types for categorization."""
    UPLOAD_ERROR = "upload"
    VALIDATION_ERROR = "validation"
    PROCESSING_ERROR = "processing"
    MODEL_ERROR = "model"
    SYSTEM_ERROR = "system"


class ErrorHandler:
    """Centralized error handling for the application."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize the error handler.
        
        Args:
            logger: Optional logger instance for error logging
        """
        self.logger = logger or logging.getLogger(__name__)
        
        # User-friendly error messages mapping
        self._error_messages = {
            # Upload errors
            "invalid_format": "Invalid image format. Please upload JPG, PNG, or JPEG files.",
            "file_too_large": "Image file is too large. Please use images smaller than 10MB.",
            "file_corrupted": "The uploaded file appears to be corrupted. Please try a different image.",
            "no_file_selected": "No file selected. Please choose an image file to upload.",
            
            # Validation errors
            "image_too_small": "Image is too small. Please use images with minimum dimensions of 100x100 pixels.",
            "unsupported_mode": "Unsupported image color mode. Please use RGB or grayscale images.",
            "invalid_dimensions": "Invalid image dimensions. Please check your image file.",
            
            # Processing errors
            "preprocessing_failed": "Image preprocessing failed. Please try a different image.",
            "memory_insufficient": "Insufficient memory to process this image. Please try a smaller image.",
            "processing_timeout": "Image processing timed out. Please try again.",
            
            # Model errors
            "model_not_found": "Model not found. Please contact system administrator.",
            "model_load_failed": "Failed to load the classification model. Please try again later.",
            "prediction_failed": "Prediction failed. Please try uploading a different image.",
            "model_incompatible": "Model is incompatible with the current system version.",
            
            # System errors
            "system_busy": "System is busy. Please try again in a moment.",
            "network_error": "Network error occurred. Please check your connection and try again.",
            "storage_error": "Storage error occurred. Please try again.",
            "unknown_error": "An unexpected error occurred. Please try again or contact support."
        }
    
    def handle_upload_error(self, error: Exception, file_info: Optional[Dict[str, Any]] = None) -> str:
        """
        Convert upload errors to user-friendly messages.
        
        Args:
            error: The exception that occurred
            file_info: Optional file information for context
            
        Returns:
            str: User-friendly error message
        """
        error_key = "unknown_error"
        
        if isinstance(error, ValueError):
            if "format" in str(error).lower():
                error_key = "invalid_format"
            elif "size" in str(error).lower():
                error_key = "image_too_small"
            else:
                error_key = "invalid_dimensions"
        elif isinstance(error, MemoryError):
            error_key = "file_too_large"
        elif isinstance(error, (IOError, OSError)):
            error_key = "file_corrupted"
        elif isinstance(error, FileNotFoundError):
            error_key = "no_file_selected"
        
        # Log the technical error details
        self.logger.error(f"Upload error: {type(error).__name__}: {str(error)}")
        if file_info:
            self.logger.error(f"File info: {file_info}")
        
        return self._error_messages[error_key]
    
    def handle_validation_error(self, error: Exception, image_info: Optional[Dict[str, Any]] = None) -> str:
        """
        Handle image validation errors.
        
        Args:
            error: The validation exception
            image_info: Optional image information for context
            
        Returns:
            str: User-friendly error message
        """
        error_key = "unknown_error"
        
        if isinstance(error, ValueError):
            error_msg = str(error).lower()
            if "format" in error_msg or "mode" in error_msg:
                error_key = "unsupported_mode"
            elif "size" in error_msg or "dimension" in error_msg:
                error_key = "image_too_small"
            else:
                error_key = "invalid_dimensions"
        
        # Log validation error details
        self.logger.warning(f"Validation error: {type(error).__name__}: {str(error)}")
        if image_info:
            self.logger.warning(f"Image info: {image_info}")
        
        return self._error_messages[error_key]
    
    def handle_processing_error(self, error: Exception, processing_stage: Optional[str] = None) -> str:
        """
        Handle image processing errors.
        
        Args:
            error: The processing exception
            processing_stage: Optional stage where error occurred
            
        Returns:
            str: User-friendly error message
        """
        error_key = "unknown_error"
        
        if isinstance(error, MemoryError):
            error_key = "memory_insufficient"
        elif isinstance(error, TimeoutError):
            error_key = "processing_timeout"
        elif isinstance(error, (ValueError, RuntimeError)):
            error_key = "preprocessing_failed"
        
        # Log processing error details
        self.logger.error(f"Processing error at stage '{processing_stage}': {type(error).__name__}: {str(error)}")
        
        return self._error_messages[error_key]
    
    def handle_model_error(self, error: Exception, model_operation: Optional[str] = None) -> str:
        """
        Handle model-related errors.
        
        Args:
            error: The model exception
            model_operation: Optional operation that failed (load, predict, etc.)
            
        Returns:
            str: User-friendly error message
        """
        error_key = "unknown_error"
        
        if isinstance(error, FileNotFoundError):
            error_key = "model_not_found"
        elif isinstance(error, (ImportError, AttributeError)):
            error_key = "model_incompatible"
        elif isinstance(error, MemoryError):
            error_key = "system_busy"
        elif "load" in str(error).lower():
            error_key = "model_load_failed"
        else:
            error_key = "prediction_failed"
        
        # Log model error details
        self.logger.error(f"Model error during '{model_operation}': {type(error).__name__}: {str(error)}")
        
        return self._error_messages[error_key]
    
    def handle_system_error(self, error: Exception, context: Optional[str] = None) -> str:
        """
        Handle general system errors.
        
        Args:
            error: The system exception
            context: Optional context where error occurred
            
        Returns:
            str: User-friendly error message
        """
        error_key = "unknown_error"
        
        if isinstance(error, ConnectionError):
            error_key = "network_error"
        elif isinstance(error, (OSError, IOError)):
            error_key = "storage_error"
        elif isinstance(error, (MemoryError, ResourceWarning)):
            error_key = "system_busy"
        
        # Log system error details
        self.logger.error(f"System error in context '{context}': {type(error).__name__}: {str(error)}")
        
        return self._error_messages[error_key]
    
    def get_error_message(self, error_key: str) -> str:
        """
        Get a user-friendly error message by key.
        
        Args:
            error_key: The error message key
            
        Returns:
            str: User-friendly error message
        """
        return self._error_messages.get(error_key, self._error_messages["unknown_error"])
    
    def log_error(self, error: Exception, error_type: ErrorType, context: Optional[Dict[str, Any]] = None) -> None:
        """
        Log an error with appropriate level and context.
        
        Args:
            error: The exception to log
            error_type: Type of error for categorization
            context: Optional context information
        """
        log_message = f"[{error_type.value.upper()}] {type(error).__name__}: {str(error)}"
        
        if context:
            log_message += f" | Context: {context}"
        
        # Use different log levels based on error type
        if error_type in [ErrorType.SYSTEM_ERROR, ErrorType.MODEL_ERROR]:
            self.logger.error(log_message)
        elif error_type == ErrorType.PROCESSING_ERROR:
            self.logger.warning(log_message)
        else:
            self.logger.info(log_message)


# Convenience function for creating a configured error handler
def create_error_handler(log_level: int = logging.INFO) -> ErrorHandler:
    """
    Create a configured error handler with logging.
    
    Args:
        log_level: Logging level (default: INFO)
        
    Returns:
        ErrorHandler: Configured error handler instance
    """
    logger = logging.getLogger("brain_tumor_detection")
    logger.setLevel(log_level)
    
    # Create console handler if none exists
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return ErrorHandler(logger)