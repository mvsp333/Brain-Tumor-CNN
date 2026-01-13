"""
Components package for the Brain Tumor Detection system.

This package contains UI components for the Streamlit application.
"""

# Import UI components
from .image_upload import ImageUploadComponent, render_image_upload_section
from .results_display import ResultsDisplayComponent, render_results_display_section

__all__ = [
    'ImageUploadComponent', 
    'render_image_upload_section',
    'ResultsDisplayComponent', 
    'render_results_display_section'
]