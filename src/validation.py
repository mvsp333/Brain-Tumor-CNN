"""
Validation utilities for the Brain Tumor Detection system.

This module provides comprehensive validation functions for image files,
formats, and properties to ensure data integrity and security.
"""

import os
import mimetypes
import sys
from pathlib import Path
from typing import List, Tuple, Optional, Union, Dict, Any
from PIL import Image
import logging

# Add parent directories to path for proper imports
current_dir = Path(__file__).parent
project_root = current_dir.parent

sys.path.insert(0, str(project_root))
sys.path.insert(0, str(current_dir))

from error_handler import ErrorHandler, ErrorType
from config.app_config import APP_CONFIG, MODEL_CONFIG


class ImageValidator:
    """
    Comprehensive image validation utility.
    
    Provides methods for validating image files, formats, dimensions,
    and other properties required for the brain tumor detection system.
    """
    
    def __init__(self, error_handler: Optional[ErrorHandler] = None):
        """
        Initialize the ImageValidator.
        
        Args:
            error_handler: Optional error handler for centralized error management
        """
        self.error_handler = error_handler or ErrorHandler()
        self.logger = logging.getLogger(__name__)
        
        # Configuration
        self.supported_formats = [fmt.lower() for fmt in APP_CONFIG.SUPPORTED_FORMATS]
        self.max_file_size_mb = APP_CONFIG.MAX_FILE_SIZE_MB
        self.min_dimensions = (100, 100)  # (width, height)
        self.max_dimensions = (5000, 5000)  # Reasonable upper limit
        
        # MIME type mapping for additional validation
        self.format_mime_map = {
            'jpg': 'image/jpeg',
            'jpeg': 'image/jpeg',
            'png': 'image/png'
        }
    
    def validate_file_extension(self, filename: str) -> Tuple[bool, str]:
        """
        Validate file extension against supported formats.
        
        Args:
            filename: Name of the file to validate
            
        Returns:
            Tuple[bool, str]: (is_valid, normalized_extension)
            
        Raises:
            ValueError: If extension is not supported
        """
        try:
            # Extract and normalize extension
            extension = Path(filename).suffix.lower().lstrip('.')
            
            if not extension:
                raise ValueError("File has no extension")
            
            if extension not in self.supported_formats:
                supported_str = ", ".join(self.supported_formats)
                raise ValueError(f"Unsupported file extension: .{extension}. Supported: {supported_str}")
            
            return True, extension
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"filename": filename})
            raise
    
    def validate_mime_type(self, file_path: Union[str, Path]) -> Tuple[bool, str]:
        """
        Validate MIME type of the file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Tuple[bool, str]: (is_valid, mime_type)
            
        Raises:
            ValueError: If MIME type is not supported
        """
        try:
            mime_type, _ = mimetypes.guess_type(str(file_path))
            
            if mime_type is None:
                raise ValueError("Could not determine file MIME type")
            
            # Check if MIME type matches supported formats
            supported_mimes = list(self.format_mime_map.values())
            if mime_type not in supported_mimes:
                raise ValueError(f"Unsupported MIME type: {mime_type}. Supported: {supported_mimes}")
            
            return True, mime_type
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"file_path": str(file_path)})
            raise
    
    def validate_file_size(self, file_path: Union[str, Path]) -> Tuple[bool, float]:
        """
        Validate file size against maximum allowed size.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Tuple[bool, float]: (is_valid, size_in_mb)
            
        Raises:
            ValueError: If file size exceeds limit
        """
        try:
            if not os.path.exists(file_path):
                raise ValueError(f"File does not exist: {file_path}")
            
            file_size_bytes = os.path.getsize(file_path)
            file_size_mb = file_size_bytes / (1024 * 1024)
            
            if file_size_mb > self.max_file_size_mb:
                raise ValueError(f"File too large: {file_size_mb:.2f}MB. Maximum allowed: {self.max_file_size_mb}MB")
            
            return True, file_size_mb
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"file_path": str(file_path)})
            raise
    
    def validate_image_integrity(self, file_path: Union[str, Path]) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate image file integrity and extract metadata.
        
        Args:
            file_path: Path to the image file
            
        Returns:
            Tuple[bool, Dict]: (is_valid, image_info)
            
        Raises:
            ValueError: If image is corrupted or invalid
        """
        try:
            with Image.open(file_path) as img:
                # Verify image integrity
                img.verify()
                
            # Reopen to get metadata (verify() closes the image)
            with Image.open(file_path) as img:
                image_info = {
                    'format': img.format,
                    'mode': img.mode,
                    'size': img.size,
                    'width': img.size[0],
                    'height': img.size[1]
                }
                
                # Additional checks
                if img.format is None:
                    raise ValueError("Could not determine image format")
                
                if img.size == (0, 0):
                    raise ValueError("Image has zero dimensions")
                
                return True, image_info
                
        except Exception as e:
            if isinstance(e, ValueError) and "image" in str(e).lower():
                # Re-raise validation errors as-is
                raise
            else:
                # Convert PIL errors to validation errors
                raise ValueError(f"Invalid or corrupted image file: {str(e)}")
    
    def validate_image_dimensions(self, width: int, height: int) -> bool:
        """
        Validate image dimensions against requirements.
        
        Args:
            width: Image width in pixels
            height: Image height in pixels
            
        Returns:
            bool: True if dimensions are valid
            
        Raises:
            ValueError: If dimensions are invalid
        """
        try:
            min_width, min_height = self.min_dimensions
            max_width, max_height = self.max_dimensions
            
            # Check minimum dimensions
            if width < min_width or height < min_height:
                raise ValueError(f"Image too small: {width}x{height}. Minimum: {min_width}x{min_height}")
            
            # Check maximum dimensions
            if width > max_width or height > max_height:
                raise ValueError(f"Image too large: {width}x{height}. Maximum: {max_width}x{max_height}")
            
            return True
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"dimensions": f"{width}x{height}"})
            raise
    
    def validate_image_mode(self, mode: str) -> bool:
        """
        Validate image color mode.
        
        Args:
            mode: PIL image mode (e.g., 'RGB', 'L', 'RGBA')
            
        Returns:
            bool: True if mode is supported
            
        Raises:
            ValueError: If mode is not supported
        """
        try:
            supported_modes = ['RGB', 'L', 'RGBA']
            
            if mode not in supported_modes:
                raise ValueError(f"Unsupported image mode: {mode}. Supported: {supported_modes}")
            
            return True
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"mode": mode})
            raise
    
    def validate_complete_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Perform complete validation of an image file.
        
        This method runs all validation checks and returns comprehensive
        information about the file.
        
        Args:
            file_path: Path to the image file
            
        Returns:
            Dict[str, Any]: Complete validation results and file information
            
        Raises:
            ValueError: If any validation check fails
        """
        try:
            file_path = Path(file_path)
            results = {
                'file_path': str(file_path),
                'filename': file_path.name,
                'is_valid': False,
                'validation_errors': []
            }
            
            try:
                # 1. Validate file extension
                is_valid_ext, extension = self.validate_file_extension(file_path.name)
                results['extension'] = extension
                results['extension_valid'] = is_valid_ext
                
                # 2. Validate MIME type
                is_valid_mime, mime_type = self.validate_mime_type(file_path)
                results['mime_type'] = mime_type
                results['mime_valid'] = is_valid_mime
                
                # 3. Validate file size
                is_valid_size, size_mb = self.validate_file_size(file_path)
                results['size_mb'] = size_mb
                results['size_valid'] = is_valid_size
                
                # 4. Validate image integrity and get metadata
                is_valid_image, image_info = self.validate_image_integrity(file_path)
                results.update(image_info)
                results['image_valid'] = is_valid_image
                
                # 5. Validate dimensions
                width, height = image_info['size']
                is_valid_dims = self.validate_image_dimensions(width, height)
                results['dimensions_valid'] = is_valid_dims
                
                # 6. Validate image mode
                is_valid_mode = self.validate_image_mode(image_info['mode'])
                results['mode_valid'] = is_valid_mode
                
                # All validations passed
                results['is_valid'] = True
                
            except ValueError as ve:
                results['validation_errors'].append(str(ve))
                results['is_valid'] = False
                raise ve
            
            return results
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.VALIDATION_ERROR, {"file_path": str(file_path)})
            raise
    
    def get_validation_summary(self, file_path: Union[str, Path]) -> str:
        """
        Get a human-readable validation summary for a file.
        
        Args:
            file_path: Path to the image file
            
        Returns:
            str: Validation summary message
        """
        try:
            results = self.validate_complete_file(file_path)
            
            if results['is_valid']:
                return (f"✓ Valid image file: {results['filename']} "
                       f"({results['width']}x{results['height']}, "
                       f"{results['format']}, {results['size_mb']:.2f}MB)")
            else:
                errors = "; ".join(results['validation_errors'])
                return f"✗ Invalid image file: {results['filename']} - {errors}"
                
        except Exception as e:
            return f"✗ Validation failed: {str(e)}"


# Convenience functions for quick validation
def validate_image_file(file_path: Union[str, Path], 
                       error_handler: Optional[ErrorHandler] = None) -> bool:
    """
    Quick validation function for image files.
    
    Args:
        file_path: Path to the image file
        error_handler: Optional error handler
        
    Returns:
        bool: True if file is valid
        
    Raises:
        ValueError: If validation fails
    """
    validator = ImageValidator(error_handler)
    results = validator.validate_complete_file(file_path)
    return results['is_valid']


def get_supported_formats() -> List[str]:
    """
    Get list of supported image formats.
    
    Returns:
        List[str]: List of supported file extensions
    """
    return APP_CONFIG.SUPPORTED_FORMATS.copy()


def is_supported_format(filename: str) -> bool:
    """
    Check if filename has a supported format.
    
    Args:
        filename: Name of the file to check
        
    Returns:
        bool: True if format is supported
    """
    try:
        extension = Path(filename).suffix.lower().lstrip('.')
        return extension in [fmt.lower() for fmt in APP_CONFIG.SUPPORTED_FORMATS]
    except Exception:
        return False