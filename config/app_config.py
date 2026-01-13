"""
Application configuration settings for the Brain Tumor Detection system.
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class ModelConfig:
    """Configuration for the CNN model"""
    INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)
    NUM_CLASSES: int = 4
    CLASS_NAMES: List[str] = None
    MODEL_PATH: str = "models/brain_tumor_model.h5"
    
    def __post_init__(self):
        if self.CLASS_NAMES is None:
            self.CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']

@dataclass
class AppConfig:
    """General application configuration"""
    MAX_FILE_SIZE_MB: int = 10
    SUPPORTED_FORMATS: List[str] = None
    PROCESSING_TIMEOUT_SECONDS: int = 10
    TEMP_DIR: str = "temp"
    
    def __post_init__(self):
        if self.SUPPORTED_FORMATS is None:
            self.SUPPORTED_FORMATS = ['jpg', 'jpeg', 'png']

# Global configuration instances
MODEL_CONFIG = ModelConfig()
APP_CONFIG = AppConfig()

# Environment-based settings
DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
TEMP_DIR = PROJECT_ROOT / APP_CONFIG.TEMP_DIR