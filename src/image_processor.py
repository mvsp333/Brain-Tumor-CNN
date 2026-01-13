"""
Image processing utilities for the Brain Tumor Detection system.

This module provides the ImageProcessor class for handling MRI image preprocessing,
validation, and normalization for CNN model input with secure data handling.
"""

import numpy as np
from PIL import Image, ImageOps
from typing import Tuple, Optional, Union
import logging
from pathlib import Path
import io
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from error_handler import ErrorHandler, ErrorType
from models import ImageData, ModelConfig
from validation import ImageValidator, validate_image_file
from security_handler import get_secure_handler, SecureDataHandler

# Try to import config, use fallback if not available
try:
    from config.app_config import APP_CONFIG, MODEL_CONFIG
except ImportError:
    # Fallback configuration
    class FallbackAppConfig:
        MAX_FILE_SIZE_MB = 10
        SUPPORTED_FORMATS = ['jpg', 'jpeg', 'png']
        PROCESSING_TIMEOUT_SECONDS = 10
    
    class FallbackModelConfig:
        INPUT_SHAPE = (224, 224, 3)
        NUM_CLASSES = 4
        CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    APP_CONFIG = FallbackAppConfig()
    MODEL_CONFIG = FallbackModelConfig()


class ImageProcessor:
    """
    Handles image preprocessing, validation, and normalization for CNN input.
    
    This class provides methods to validate, resize, and normalize MRI images
    to prepare them for classification by the CNN model.
    """
    
    def __init__(self, error_handler: Optional[ErrorHandler] = None):
        """
        Initialize the ImageProcessor.
        
        Args:
            error_handler: Optional error handler for centralized error management
        """
        self.error_handler = error_handler or ErrorHandler()
        self.logger = logging.getLogger(__name__)
        
        # Initialize secure data handler
        self.secure_handler = get_secure_handler()
        
        # Initialize image validator
        self.validator = ImageValidator(self.error_handler)
        
        # Configuration from app config
        self.max_file_size_mb = APP_CONFIG.MAX_FILE_SIZE_MB
        self.supported_formats = [fmt.lower() for fmt in APP_CONFIG.SUPPORTED_FORMATS]
        self.target_size = MODEL_CONFIG.INPUT_SHAPE[:2]  # (height, width)
        self.rescale_factor = 1.0 / 255.0
        
        # Minimum image dimensions
        self.min_width = 100
        self.min_height = 100
    
    def validate_image(self, image: Image.Image, filename: str = "") -> bool:
        """
        Validate image format, size, and properties.
        
        Args:
            image: PIL Image object to validate
            filename: Optional filename for error context
            
        Returns:
            bool: True if image is valid for processing
            
        Raises:
            ValueError: If image validation fails
        """
        try:
            # Check if image is None
            if image is None:
                raise ValueError("Image is None or could not be loaded")
            
            # Check image mode (should be RGB or grayscale)
            if image.mode not in ['RGB', 'L', 'RGBA']:
                raise ValueError(f"Unsupported image mode: {image.mode}. Supported modes: RGB, L (grayscale)")
            
            # Check minimum dimensions
            width, height = image.size
            if width < self.min_width or height < self.min_height:
                raise ValueError(f"Image too small: {width}x{height}. Minimum size: {self.min_width}x{self.min_height}")
            
            # Check maximum dimensions (reasonable limit to prevent memory issues)
            max_dimension = 5000
            if width > max_dimension or height > max_dimension:
                raise ValueError(f"Image too large: {width}x{height}. Maximum dimension: {max_dimension}")
            
            # Estimate file size and check limit
            channels = 3 if image.mode in ['RGB', 'RGBA'] else 1
            estimated_size_mb = (width * height * channels) / (1024 * 1024)
            if estimated_size_mb > self.max_file_size_mb:
                raise ValueError(f"Image file too large: ~{estimated_size_mb:.1f}MB. Maximum: {self.max_file_size_mb}MB")
            
            return True
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"filename": filename})
            raise
    
    def validate_file_format(self, file_path: Union[str, Path], file_extension: str = "") -> bool:
        """
        Validate file format based on extension and magic bytes.
        
        Args:
            file_path: Path to the image file
            file_extension: File extension (if not provided, extracted from path)
            
        Returns:
            bool: True if file format is supported
            
        Raises:
            ValueError: If file format is not supported
        """
        try:
            # Use the comprehensive validator for complete file validation
            validation_results = self.validator.validate_complete_file(file_path)
            
            if not validation_results['is_valid']:
                # Get the first validation error
                error_msg = validation_results['validation_errors'][0] if validation_results['validation_errors'] else "File validation failed"
                raise ValueError(error_msg)
            
            return True
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"file_path": str(file_path)})
            raise
    
    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """
        Preprocess image for CNN model input.
        
        This method:
        1. Converts image to RGB if needed
        2. Resizes to target dimensions
        3. Normalizes pixel values to [0, 1] range
        4. Converts to numpy array with correct shape
        
        Args:
            image: PIL Image object to preprocess
            
        Returns:
            np.ndarray: Preprocessed image array with shape (height, width, channels)
            
        Raises:
            ValueError: If preprocessing fails
        """
        try:
            # Create a copy to avoid modifying the original
            processed_image = image.copy()
            
            # Convert to RGB if needed
            if processed_image.mode == 'RGBA':
                # Convert RGBA to RGB by compositing over white background
                background = Image.new('RGB', processed_image.size, (255, 255, 255))
                background.paste(processed_image, mask=processed_image.split()[-1])  # Use alpha channel as mask
                processed_image = background
            elif processed_image.mode == 'L':
                # Convert grayscale to RGB
                processed_image = processed_image.convert('RGB')
            elif processed_image.mode != 'RGB':
                # Convert any other mode to RGB
                processed_image = processed_image.convert('RGB')
            
            # Resize to target dimensions using high-quality resampling
            target_width, target_height = self.target_size
            processed_image = processed_image.resize(
                (target_width, target_height), 
                Image.Resampling.LANCZOS
            )
            
            # Convert to numpy array
            image_array = np.array(processed_image, dtype=np.float32)
            
            # Normalize pixel values to [0, 1] range
            image_array = image_array * self.rescale_factor
            
            # Ensure the array has the correct shape (height, width, channels)
            if len(image_array.shape) == 2:
                # If somehow we still have grayscale, add channel dimension
                image_array = np.expand_dims(image_array, axis=-1)
                image_array = np.repeat(image_array, 3, axis=-1)
            
            # Verify final shape
            expected_shape = (target_height, target_width, 3)
            if image_array.shape != expected_shape:
                raise ValueError(f"Preprocessed image has incorrect shape: {image_array.shape}. Expected: {expected_shape}")
            
            # Verify value range
            if image_array.min() < 0 or image_array.max() > 1:
                raise ValueError(f"Preprocessed image values out of range [0, 1]: min={image_array.min()}, max={image_array.max()}")
            
            return image_array
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.PROCESSING_ERROR, {"processing_stage": "preprocess_image"})
            raise
    
    def resize_image(self, image: Image.Image, target_size: Optional[Tuple[int, int]] = None, 
                    maintain_aspect_ratio: bool = False) -> Image.Image:
        """
        Resize image to specified dimensions.
        
        Args:
            image: PIL Image object to resize
            target_size: Target (width, height). If None, uses model's target size
            maintain_aspect_ratio: If True, maintains aspect ratio with padding
            
        Returns:
            Image.Image: Resized image
            
        Raises:
            ValueError: If resizing fails
        """
        try:
            if target_size is None:
                target_size = self.target_size
            
            target_width, target_height = target_size
            
            if maintain_aspect_ratio:
                # Calculate scaling factor to fit within target size
                original_width, original_height = image.size
                scale_w = target_width / original_width
                scale_h = target_height / original_height
                scale = min(scale_w, scale_h)
                
                # Calculate new size maintaining aspect ratio
                new_width = int(original_width * scale)
                new_height = int(original_height * scale)
                
                # Resize image
                resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                # Create new image with target size and paste resized image centered
                final_image = Image.new('RGB', (target_width, target_height), (0, 0, 0))
                paste_x = (target_width - new_width) // 2
                paste_y = (target_height - new_height) // 2
                final_image.paste(resized_image, (paste_x, paste_y))
                
                return final_image
            else:
                # Simple resize without maintaining aspect ratio
                return image.resize((target_width, target_height), Image.Resampling.LANCZOS)
                
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.PROCESSING_ERROR, {"processing_stage": "resize_image"})
            raise
    
    def normalize_image(self, image_array: np.ndarray) -> np.ndarray:
        """
        Normalize image array to [0, 1] range.
        
        Args:
            image_array: Image array to normalize
            
        Returns:
            np.ndarray: Normalized image array
            
        Raises:
            ValueError: If normalization fails
        """
        try:
            # Ensure input is numpy array
            if not isinstance(image_array, np.ndarray):
                image_array = np.array(image_array)
            
            # Convert to float32 if needed
            if image_array.dtype != np.float32:
                image_array = image_array.astype(np.float32)
            
            # Check if already normalized
            if image_array.max() <= 1.0 and image_array.min() >= 0.0:
                return image_array
            
            # Normalize from [0, 255] to [0, 1]
            if image_array.max() > 1.0:
                image_array = image_array / 255.0
            
            # Clip values to ensure they're in [0, 1] range
            image_array = np.clip(image_array, 0.0, 1.0)
            
            return image_array
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.PROCESSING_ERROR, {"processing_stage": "normalize_image"})
            raise
    
    def create_image_data(self, image: Image.Image, filename: str) -> ImageData:
        """
        Create ImageData object from PIL Image with validation.
        
        Args:
            image: PIL Image object
            filename: Original filename
            
        Returns:
            ImageData: Validated ImageData object
            
        Raises:
            ValueError: If image validation fails
        """
        try:
            # Validate the image first
            self.validate_image(image, filename)
            
            # Extract image information
            size = image.size  # (width, height)
            format_str = image.format or Path(filename).suffix.lower().lstrip('.')
            
            # Create ImageData object
            from datetime import datetime
            image_data = ImageData(
                image=image,
                filename=filename,
                size=size,
                format=format_str,
                upload_time=datetime.now()
            )
            
            # Validate using ImageData's validation method
            if not image_data.is_valid():
                raise ValueError("Image failed ImageData validation")
            
            return image_data
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"filename": filename})
            raise
    
    def process_uploaded_file(self, uploaded_file, filename: str = "") -> Tuple[np.ndarray, ImageData]:
        """
        Complete processing pipeline for uploaded files with secure handling.
        
        Args:
            uploaded_file: Uploaded file object (Streamlit UploadedFile or file path)
            filename: Optional filename override
            
        Returns:
            Tuple[np.ndarray, ImageData]: Preprocessed image array and ImageData object
            
        Raises:
            ValueError: If processing fails at any stage
        """
        try:
            # Handle different input types with secure processing
            if hasattr(uploaded_file, 'name'):
                # Streamlit UploadedFile - process in memory
                actual_filename = filename or uploaded_file.name
                
                # Read file content into memory buffer with error handling
                try:
                    # Check if file has getvalue method (Streamlit UploadedFile)
                    if hasattr(uploaded_file, 'getvalue'):
                        file_content = uploaded_file.getvalue()
                    else:
                        # Try read method
                        file_content = uploaded_file.read()
                        if hasattr(uploaded_file, 'seek'):
                            uploaded_file.seek(0)  # Reset file pointer for potential re-use
                except Exception as read_error:
                    raise ValueError(f"Failed to read uploaded file: {str(read_error)}")
                
                # Process from memory buffer (no temporary files)
                image = Image.open(io.BytesIO(file_content))
                
                # Log privacy-safe hash for debugging
                content_hash = self.secure_handler.generate_privacy_hash(file_content)
                self.logger.debug(f"Processing uploaded file (hash: {content_hash})")
                
            elif isinstance(uploaded_file, (str, Path)):
                # File path - validate and process with secure temp handling
                actual_filename = filename or Path(uploaded_file).name
                self.validate_file_format(uploaded_file)
                
                # For file paths, we need to read the file
                with open(uploaded_file, 'rb') as f:
                    file_content = f.read()
                
                # Process from memory buffer
                image = Image.open(io.BytesIO(file_content))
                
                # Log privacy-safe hash
                content_hash = self.secure_handler.generate_privacy_hash(file_content)
                self.logger.debug(f"Processing file path (hash: {content_hash})")
                
            else:
                # Assume it's a file-like object
                actual_filename = filename or "uploaded_image"
                
                # Read content if possible
                if hasattr(uploaded_file, 'read'):
                    file_content = uploaded_file.read()
                    if hasattr(uploaded_file, 'seek'):
                        uploaded_file.seek(0)
                    image = Image.open(io.BytesIO(file_content))
                else:
                    # Direct PIL processing
                    image = Image.open(uploaded_file)
            
            # Create ImageData object with validation
            image_data = self.create_image_data(image, actual_filename)
            
            # Preprocess image for model input (all in memory)
            processed_array = self.preprocess_image(image)
            
            # Clear sensitive variables from memory
            if 'file_content' in locals():
                del file_content
            
            self.logger.info(f"Successfully processed image: {actual_filename} (secure)")
            
            return processed_array, image_data
            
        except Exception as e:
            error_msg = self.error_handler.handle_upload_error(e, {"filename": filename})
            self.logger.error(f"Failed to process uploaded file: {error_msg}")
            raise ValueError(error_msg) from e
    
    def process_with_secure_temp(self, uploaded_file, filename: str = "") -> Tuple[np.ndarray, ImageData]:
        """
        Process uploaded file using secure temporary file handling when needed.
        
        This method is used when in-memory processing is not possible.
        
        Args:
            uploaded_file: Uploaded file object
            filename: Optional filename override
            
        Returns:
            Tuple[np.ndarray, ImageData]: Preprocessed image array and ImageData object
        """
        try:
            actual_filename = filename or getattr(uploaded_file, 'name', 'temp_image')
            
            # Determine file extension for temp file
            file_ext = Path(actual_filename).suffix or '.jpg'
            
            # Use secure temporary file context
            with self.secure_handler.secure_temp_file_context(suffix=file_ext) as temp_file:
                # Write uploaded content to secure temp file
                if hasattr(uploaded_file, 'read'):
                    content = uploaded_file.read()
                    temp_file.write_bytes(content)
                    if hasattr(uploaded_file, 'seek'):
                        uploaded_file.seek(0)
                else:
                    # Copy file if it's a path
                    import shutil
                    shutil.copy2(uploaded_file, temp_file)
                
                # Process the temporary file
                self.validate_file_format(temp_file)
                image = Image.open(temp_file)
                
                # Create ImageData and preprocess
                image_data = self.create_image_data(image, actual_filename)
                processed_array = self.preprocess_image(image)
                
                # Log secure processing
                self.logger.info(f"Processed with secure temp file: {actual_filename}")
                
                return processed_array, image_data
                
                # Temp file is automatically cleaned up by context manager
                
        except Exception as e:
            error_msg = self.error_handler.handle_upload_error(e, {"filename": filename})
            self.logger.error(f"Failed to process with secure temp: {error_msg}")
            raise ValueError(error_msg) from e