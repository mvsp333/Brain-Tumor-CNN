"""
Logging Configuration for Brain Tumor Detection System.

This module provides configuration settings for secure logging,
monitoring, and application tracking.
"""

import os
from pathlib import Path
from typing import Dict, Any


class LoggingConfig:
    """Configuration settings for application logging."""
    
    # Log levels
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO').upper()
    
    # Log directory
    LOG_DIR = Path(os.getenv('LOG_DIR', 'logs'))
    
    # Log file settings
    MAX_LOG_FILE_SIZE_MB = int(os.getenv('MAX_LOG_FILE_SIZE_MB', '10'))
    MAX_LOG_BACKUP_COUNT = int(os.getenv('MAX_LOG_BACKUP_COUNT', '5'))
    
    # Error log settings
    MAX_ERROR_LOG_SIZE_MB = int(os.getenv('MAX_ERROR_LOG_SIZE_MB', '5'))
    MAX_ERROR_BACKUP_COUNT = int(os.getenv('MAX_ERROR_BACKUP_COUNT', '3'))
    
    # Log retention
    LOG_RETENTION_DAYS = int(os.getenv('LOG_RETENTION_DAYS', '30'))
    
    # Monitoring settings
    ENABLE_METRICS_LOGGING = os.getenv('ENABLE_METRICS_LOGGING', 'true').lower() == 'true'
    METRICS_LOG_INTERVAL_MINUTES = int(os.getenv('METRICS_LOG_INTERVAL_MINUTES', '60'))
    
    # Security settings
    ENABLE_SECURE_DELETION = os.getenv('ENABLE_SECURE_DELETION', 'true').lower() == 'true'
    LOG_FILE_PERMISSIONS = int(os.getenv('LOG_FILE_PERMISSIONS', '0o600'), 8)
    
    # Privacy settings
    HASH_SENSITIVE_DATA = os.getenv('HASH_SENSITIVE_DATA', 'true').lower() == 'true'
    REDACT_FILE_PATHS = os.getenv('REDACT_FILE_PATHS', 'true').lower() == 'true'
    
    @classmethod
    def get_log_format(cls) -> str:
        """Get the log format string."""
        return '%(asctime)s - %(name)s - %(levelname)s - %(session_id)s - %(message)s'
    
    @classmethod
    def get_date_format(cls) -> str:
        """Get the date format string."""
        return '%Y-%m-%d %H:%M:%S'
    
    @classmethod
    def get_sensitive_patterns(cls) -> list:
        """Get list of sensitive data patterns to redact."""
        return [
            'image_data', 'image_content', 'file_content', 'pixel_data',
            'image_array', 'processed_image', 'raw_image', 'image_bytes',
            'file_bytes', 'binary_data', 'upload_content'
        ]
    
    @classmethod
    def get_config_dict(cls) -> Dict[str, Any]:
        """Get all configuration as a dictionary."""
        return {
            'log_level': cls.LOG_LEVEL,
            'log_dir': str(cls.LOG_DIR),
            'max_log_file_size_mb': cls.MAX_LOG_FILE_SIZE_MB,
            'max_log_backup_count': cls.MAX_LOG_BACKUP_COUNT,
            'max_error_log_size_mb': cls.MAX_ERROR_LOG_SIZE_MB,
            'max_error_backup_count': cls.MAX_ERROR_BACKUP_COUNT,
            'log_retention_days': cls.LOG_RETENTION_DAYS,
            'enable_metrics_logging': cls.ENABLE_METRICS_LOGGING,
            'metrics_log_interval_minutes': cls.METRICS_LOG_INTERVAL_MINUTES,
            'enable_secure_deletion': cls.ENABLE_SECURE_DELETION,
            'log_file_permissions': oct(cls.LOG_FILE_PERMISSIONS),
            'hash_sensitive_data': cls.HASH_SENSITIVE_DATA,
            'redact_file_paths': cls.REDACT_FILE_PATHS
        }


# Global configuration instance
LOGGING_CONFIG = LoggingConfig()