"""
Image Upload Component for Streamlit Brain Tumor Detection Application.

This module provides the image upload functionality with format validation,
preview capabilities, and user feedback for the Streamlit frontend.
"""

import streamlit as st
from PIL import Image
import io
import sys
from pathlib import Path
from typing import Optional, Tuple
from datetime import datetime
import logging


def safe_rerun():
    """Version-compatible Streamlit rerun function."""
    if hasattr(st, 'rerun') and callable(getattr(st, 'rerun')):
        st.rerun()
    elif hasattr(st, 'experimental_rerun') and callable(getattr(st, 'experimental_rerun')):
        st.experimental_rerun()
    else:
        # Fallback: force page refresh by setting a dummy session state
        if 'rerun_counter' not in st.session_state:
            st.session_state.rerun_counter = 0
        st.session_state.rerun_counter += 1

# Add parent directories to path for proper imports
current_dir = Path(__file__).parent
src_dir = current_dir.parent
project_root = src_dir.parent

sys.path.insert(0, str(project_root))
sys.path.insert(0, str(src_dir))
sys.path.insert(0, str(current_dir))

from models import ImageData
from error_handler import ErrorHandler

# Try to import config, use fallback if not available
try:
    from config.app_config import APP_CONFIG
except ImportError:
    # Fallback configuration
    class FallbackAppConfig:
        MAX_FILE_SIZE_MB = 10
        SUPPORTED_FORMATS = ['jpg', 'jpeg', 'png']
        PROCESSING_TIMEOUT_SECONDS = 10
    
    APP_CONFIG = FallbackAppConfig()


class ImageUploadComponent:
    """
    Streamlit component for handling MRI image uploads with validation and preview.
    
    This component provides a complete image upload interface including:
    - File upload widget with format validation
    - Image preview functionality  
    - Upload error handling and user feedback
    - File size and format validation
    """
    
    def __init__(self):
        """Initialize the image upload component."""
        self.logger = logging.getLogger(__name__)
        self.max_file_size_bytes = APP_CONFIG.MAX_FILE_SIZE_MB * 1024 * 1024
        self.supported_formats = APP_CONFIG.SUPPORTED_FORMATS
    
    def render_upload_widget(self) -> Optional[ImageData]:
        """
        Render the file upload widget and handle uploaded files.
        
        Returns:
            Optional[ImageData]: ImageData object if upload successful, None otherwise
        """
        st.subheader("📤 Upload MRI Image")
        
        # Create upload widget
        uploaded_file = st.file_uploader(
            label="Choose an MRI scan image",
            type=self.supported_formats,
            help=f"Supported formats: {', '.join(self.supported_formats).upper()}. Max size: {APP_CONFIG.MAX_FILE_SIZE_MB}MB",
            key="mri_image_upload"
        )
        
        if uploaded_file is not None:
            return self._process_uploaded_file(uploaded_file)
        
        # Show upload instructions when no file is uploaded
        self._render_upload_instructions()
        return None
    
    def _process_uploaded_file(self, uploaded_file) -> Optional[ImageData]:
        """
        Process and validate an uploaded file.
        
        Args:
            uploaded_file: Streamlit UploadedFile object
            
        Returns:
            Optional[ImageData]: ImageData object if processing successful, None otherwise
        """
        try:
            # Get application monitor for logging
            from src.secure_logging import get_app_monitor
            monitor = get_app_monitor()
            
            # Validate file size
            if uploaded_file.size > self.max_file_size_bytes:
                error_msg = f"File too large: {uploaded_file.size / (1024*1024):.1f}MB. Maximum allowed: {APP_CONFIG.MAX_FILE_SIZE_MB}MB"
                st.error(f"❌ {error_msg}")
                
                # Log upload failure
                if monitor:
                    monitor.log_upload(uploaded_file.name, uploaded_file.size, success=False)
                    monitor.log_error("FILE_SIZE_ERROR", error_msg, {"filename": uploaded_file.name})
                
                return None
            
            # Validate file format
            file_extension = uploaded_file.name.split('.')[-1].lower()
            if file_extension not in self.supported_formats:
                error_msg = f"Unsupported format: {file_extension.upper()}. Supported: {', '.join(self.supported_formats).upper()}"
                st.error(f"❌ {error_msg}")
                
                # Log upload failure
                if monitor:
                    monitor.log_upload(uploaded_file.name, uploaded_file.size, success=False)
                    monitor.log_error("FORMAT_ERROR", error_msg, {"filename": uploaded_file.name})
                
                return None
            
            # Load and validate image
            image_bytes = uploaded_file.read()
            image = Image.open(io.BytesIO(image_bytes))
            
            # Create ImageData object
            image_data = ImageData(
                image=image,
                filename=uploaded_file.name,
                size=image.size,
                format=file_extension,
                upload_time=datetime.now()
            )
            
            # Validate image data
            if not image_data.is_valid():
                error_msg = "Invalid image: Image must be at least 100x100 pixels and in RGB or grayscale format"
                st.error(f"❌ {error_msg}")
                
                # Log upload failure
                if monitor:
                    monitor.log_upload(uploaded_file.name, uploaded_file.size, success=False)
                    monitor.log_error("VALIDATION_ERROR", error_msg, {"filename": uploaded_file.name})
                
                return None
            
            # Show success message
            st.success(f"✅ Image uploaded successfully: {uploaded_file.name}")
            
            # Log successful upload
            if monitor:
                monitor.log_upload(uploaded_file.name, uploaded_file.size, success=True)
            
            # Display file information
            self._display_file_info(image_data, uploaded_file.size)
            
            return image_data
            
        except Exception as e:
            error_msg = ErrorHandler.handle_upload_error(e)
            st.error(f"❌ Upload failed: {error_msg}")
            self.logger.error(f"Image upload failed: {e}")
            
            # Log upload failure
            from src.secure_logging import get_app_monitor
            monitor = get_app_monitor()
            if monitor:
                monitor.log_upload(getattr(uploaded_file, 'name', 'unknown'), 
                                 getattr(uploaded_file, 'size', 0), success=False)
                monitor.log_error("UPLOAD_ERROR", str(e), {"filename": getattr(uploaded_file, 'name', 'unknown')})
            
            return None
    
    def _display_file_info(self, image_data: ImageData, file_size_bytes: int):
        """
        Display information about the uploaded file.
        
        Args:
            image_data: The processed image data
            file_size_bytes: Size of the uploaded file in bytes
        """
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📏 Dimensions", f"{image_data.size[0]}×{image_data.size[1]}")
        
        with col2:
            st.metric("📁 File Size", f"{file_size_bytes / (1024*1024):.1f} MB")
        
        with col3:
            st.metric("🎨 Format", image_data.format.upper())
        
        with col4:
            st.metric("🎯 Mode", image_data.image.mode)
    
    def _render_upload_instructions(self):
        """Render upload instructions when no file is selected."""
        st.markdown("""
        <div style="border: 2px dashed #ccc; border-radius: 10px; padding: 2rem; text-align: center; background-color: #fafafa; margin: 1rem 0;">
            <h4 style="color: #666; margin-bottom: 1rem;">📤 Upload Your MRI Scan</h4>
            <p style="color: #888; margin-bottom: 1rem;">
                Drag and drop an image file here, or click "Browse files" to select from your computer
            </p>
            <div style="display: flex; justify-content: center; gap: 2rem; margin: 1rem 0;">
                <div>
                    <strong>✅ Supported Formats:</strong><br>
                    JPG, JPEG, PNG
                </div>
                <div>
                    <strong>📏 Requirements:</strong><br>
                    Min: 100×100 pixels<br>
                    Max: {max_size} MB
                </div>
            </div>
            <p style="color: #999; font-size: 0.9rem;">
                💡 For best results, use high-quality MRI scans with clear brain tissue visibility
            </p>
        </div>
        """.format(max_size=APP_CONFIG.MAX_FILE_SIZE_MB), unsafe_allow_html=True)
    
    def render_image_preview(self, image_data: Optional[ImageData]) -> None:
        """
        Render image preview with analysis options.
        
        Args:
            image_data: The image data to preview, or None if no image uploaded
        """
        st.subheader("🖼️ Image Preview")
        
        # Use current image from session state or new uploaded image
        current_image = st.session_state.get('current_image', None)
        display_image = current_image if current_image is not None else image_data
        
        if display_image is None:
            st.info("👆 Upload an image above to see the preview")
            return
        
        # Display the image
        st.image(
            display_image.image,
            caption=f"Uploaded: {display_image.filename}",
            use_column_width=True
        )
        
        # Image analysis options - only show Analyze button
        if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
            st.session_state['analyze_image'] = True
            st.session_state['current_image'] = display_image
            st.success("✅ Image ready for analysis!")
    
    def get_upload_status(self) -> dict:
        """
        Get the current upload status and statistics.
        
        Returns:
            dict: Upload status information
        """
        return {
            'max_file_size_mb': APP_CONFIG.MAX_FILE_SIZE_MB,
            'supported_formats': self.supported_formats,
            'has_uploaded_image': 'current_image' in st.session_state and st.session_state['current_image'] is not None
        }


def render_image_upload_section() -> Optional[ImageData]:
    """
    Convenience function to render the complete image upload section.
    
    Returns:
        Optional[ImageData]: The uploaded image data if successful
    """
    upload_component = ImageUploadComponent()
    
    # Create two columns for upload and preview
    col1, col2 = st.columns([1, 1])
    
    with col1:
        image_data = upload_component.render_upload_widget()
    
    with col2:
        upload_component.render_image_preview(image_data)
    
    # Store image data in session state for use in other components
    if image_data is not None:
        st.session_state['current_image'] = image_data
    
    # Return the current image
    return st.session_state.get('current_image', image_data)


# Session state management functions
def get_current_image() -> Optional[ImageData]:
    """Get the currently uploaded image from session state."""
    return st.session_state.get('current_image', None)


def clear_current_image():
    """Clear the current image from session state."""
    if 'current_image' in st.session_state:
        del st.session_state['current_image']
    if 'analyze_image' in st.session_state:
        del st.session_state['analyze_image']


def should_analyze_image() -> bool:
    """Check if the current image should be analyzed."""
    return st.session_state.get('analyze_image', False)