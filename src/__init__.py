"""
Brain Tumor Detection System

A web-based application for classifying brain tumors from MRI scans
using Convolutional Neural Networks.
"""

import sys
from pathlib import Path

# Add parent directories to path for proper imports
current_dir = Path(__file__).parent
project_root = current_dir.parent

sys.path.insert(0, str(project_root))
sys.path.insert(0, str(current_dir))

__version__ = "1.0.0"
__author__ = "Brain Tumor Detection Team"

# Import core components for easy access
from models import ImageData, PredictionResult, ModelConfig
from error_handler import ErrorHandler, ErrorType, create_error_handler

__all__ = [
    "ImageData",
    "PredictionResult", 
    "ModelConfig",
    "ErrorHandler",
    "ErrorType",
    "create_error_handler"
]