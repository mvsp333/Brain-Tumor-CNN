"""
Secure Logging Configuration for Brain Tumor Detection System.

This module implements secure logging that excludes sensitive image data
and provides application monitoring and error tracking capabilities.
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
import json
import hashlib
from dataclasses import dataclass, asdict

# Add parent directory to path for config imports
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from src.security_handler import get_secure_handler

# Try to import logging config, use fallback if not available
try:
    from config.logging_config import LOGGING_CONFIG
except ImportError:
    # Fallback logging configuration
    class FallbackLoggingConfig:
        LOG_LEVEL = 'INFO'
        LOG_DIR = Path('logs')
        MAX_LOG_FILE_SIZE_MB = 10
        MAX_LOG_BACKUP_COUNT = 5
        MAX_ERROR_LOG_SIZE_MB = 5
        MAX_ERROR_BACKUP_COUNT = 3
        LOG_RETENTION_DAYS = 30
        ENABLE_METRICS_LOGGING = True
        METRICS_LOG_INTERVAL_MINUTES = 60
        ENABLE_SECURE_DELETION = True
        LOG_FILE_PERMISSIONS = 0o600
        HASH_SENSITIVE_DATA = True
        REDACT_FILE_PATHS = True
        
        @classmethod
        def get_log_format(cls) -> str:
            return '%(asctime)s - %(name)s - %(levelname)s - %(session_id)s - %(message)s'
        
        @classmethod
        def get_date_format(cls) -> str:
            return '%Y-%m-%d %H:%M:%S'
        
        @classmethod
        def get_sensitive_patterns(cls) -> list:
            return [
                'image_data', 'image_content', 'file_content', 'pixel_data',
                'image_array', 'processed_image', 'raw_image', 'image_bytes',
                'file_bytes', 'binary_data', 'upload_content'
            ]
    
    LOGGING_CONFIG = FallbackLoggingConfig()


@dataclass
class LogEntry:
    """Structured log entry for application monitoring."""
    timestamp: str
    level: str
    module: str
    message: str
    session_id: str
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert log entry to dictionary."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Convert log entry to JSON string."""
        return json.dumps(self.to_dict(), default=str)


class SecureFormatter(logging.Formatter):
    """
    Custom formatter that sanitizes sensitive data from log messages.
    """
    
    # Sensitive patterns to redact
    SENSITIVE_PATTERNS = LOGGING_CONFIG.get_sensitive_patterns()
    
    def __init__(self, fmt=None, datefmt=None, style='%'):
        """Initialize the secure formatter."""
        super().__init__(fmt, datefmt, style)
        self.secure_handler = get_secure_handler()
    
    def format(self, record):
        """Format log record with sensitive data sanitization."""
        # Create a copy of the record to avoid modifying the original
        record_copy = logging.makeLogRecord(record.__dict__)
        
        # Sanitize the message
        record_copy.msg = self._sanitize_message(str(record_copy.msg))
        
        # Sanitize any args
        if record_copy.args:
            sanitized_args = []
            for arg in record_copy.args:
                if isinstance(arg, (dict, list)):
                    sanitized_args.append(self._sanitize_data_structure(arg))
                else:
                    sanitized_args.append(self._sanitize_message(str(arg)))
            record_copy.args = tuple(sanitized_args)
        
        # Add session information
        session_info = self.secure_handler.get_session_info()
        record_copy.session_id = session_info['session_id']
        
        return super().format(record_copy)
    
    def _sanitize_message(self, message: str) -> str:
        """Sanitize a log message by removing sensitive data."""
        sanitized = message
        
        # Replace sensitive patterns with privacy-safe hashes
        for pattern in self.SENSITIVE_PATTERNS:
            if pattern in sanitized.lower():
                # Generate a privacy hash for the sensitive data
                data_hash = self.secure_handler.generate_privacy_hash(message)
                sanitized = sanitized.replace(pattern, f"{pattern}_hash_{data_hash}")
        
        # Remove potential file paths that might contain sensitive info
        import re
        # Replace file paths with just the filename
        sanitized = re.sub(r'[/\\][\w\-_./\\]+\.(jpg|jpeg|png|gif|bmp)', 
                          r'[FILE].\1', sanitized, flags=re.IGNORECASE)
        
        return sanitized
    
    def _sanitize_data_structure(self, data):
        """Recursively sanitize data structures."""
        if isinstance(data, dict):
            sanitized = {}
            for key, value in data.items():
                if any(pattern in key.lower() for pattern in self.SENSITIVE_PATTERNS):
                    # Replace sensitive data with hash
                    sanitized[key] = f"[REDACTED_HASH_{self.secure_handler.generate_privacy_hash(str(value))}]"
                elif isinstance(value, (dict, list)):
                    sanitized[key] = self._sanitize_data_structure(value)
                else:
                    sanitized[key] = value
            return sanitized
        elif isinstance(data, list):
            return [self._sanitize_data_structure(item) for item in data]
        else:
            return data


class ApplicationMonitor:
    """
    Application monitoring and metrics collection.
    """
    
    def __init__(self):
        """Initialize the application monitor."""
        self.logger = logging.getLogger('app_monitor')
        self.secure_handler = get_secure_handler()
        self._metrics: Dict[str, Any] = {
            'total_uploads': 0,
            'total_predictions': 0,
            'total_errors': 0,
            'session_start': datetime.now(),
            'processing_times': [],
            'error_types': {}
        }
    
    def log_upload(self, filename: str, file_size: int, success: bool = True):
        """Log an image upload event."""
        self._metrics['total_uploads'] += 1
        
        # Create privacy-safe filename hash
        filename_hash = self.secure_handler.generate_privacy_hash(filename)
        
        self.logger.info(f"Image upload: filename_hash={filename_hash}, "
                        f"size={file_size}, success={success}")
        
        if not success:
            self._metrics['total_errors'] += 1
    
    def log_prediction(self, processing_time: float, top_prediction: str, 
                      confidence: float, success: bool = True):
        """Log a prediction event."""
        self._metrics['total_predictions'] += 1
        
        if success:
            # Ensure processing_time is a float
            try:
                proc_time = float(processing_time)
            except (ValueError, TypeError):
                proc_time = 0.0
            
            # Ensure confidence is a float
            try:
                conf = float(confidence)
            except (ValueError, TypeError):
                conf = 0.0
            
            self._metrics['processing_times'].append(proc_time)
            self.logger.info(f"Prediction completed: time={proc_time:.3f}s, "
                           f"prediction={str(top_prediction)}, confidence={conf:.3f}")
        else:
            self._metrics['total_errors'] += 1
            self.logger.error(f"Prediction failed: time={processing_time:.3f}s")
    
    def log_error(self, error_type: str, error_message: str, context: Dict[str, Any] = None):
        """Log an error event."""
        self._metrics['total_errors'] += 1
        
        if error_type not in self._metrics['error_types']:
            self._metrics['error_types'][error_type] = 0
        self._metrics['error_types'][error_type] += 1
        
        # Sanitize context
        safe_context = {}
        if context:
            for key, value in context.items():
                if 'image' in key.lower() or 'file' in key.lower():
                    safe_context[key] = f"[HASH_{self.secure_handler.generate_privacy_hash(str(value))}]"
                else:
                    safe_context[key] = value
        
        self.logger.error(f"Error occurred: type={error_type}, "
                         f"message={error_message}, context={safe_context}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current application metrics."""
        metrics = self._metrics.copy()
        
        # Calculate derived metrics
        if metrics['processing_times']:
            metrics['avg_processing_time'] = sum(metrics['processing_times']) / len(metrics['processing_times'])
            metrics['max_processing_time'] = max(metrics['processing_times'])
            metrics['min_processing_time'] = min(metrics['processing_times'])
        else:
            metrics['avg_processing_time'] = 0
            metrics['max_processing_time'] = 0
            metrics['min_processing_time'] = 0
        
        # Session duration
        metrics['session_duration'] = datetime.now() - metrics['session_start']
        
        # Success rate
        total_operations = metrics['total_uploads'] + metrics['total_predictions']
        if total_operations > 0:
            metrics['success_rate'] = 1 - (metrics['total_errors'] / total_operations)
        else:
            metrics['success_rate'] = 1.0
        
        return metrics
    
    def log_metrics_summary(self):
        """Log a summary of current metrics."""
        metrics = self.get_metrics()
        
        self.logger.info(f"Metrics Summary: uploads={metrics['total_uploads']}, "
                        f"predictions={metrics['total_predictions']}, "
                        f"errors={metrics['total_errors']}, "
                        f"success_rate={metrics['success_rate']:.3f}, "
                        f"avg_time={metrics['avg_processing_time']:.3f}s")


class SecureLogManager:
    """
    Manages secure logging configuration for the application.
    """
    
    def __init__(self, log_level: str = None, log_dir: Optional[Path] = None):
        """
        Initialize the secure log manager.
        
        Args:
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_dir: Directory for log files (if None, uses config default)
        """
        self.log_level = getattr(logging, (log_level or LOGGING_CONFIG.LOG_LEVEL).upper())
        self.log_dir = log_dir or LOGGING_CONFIG.LOG_DIR
        self.secure_handler = get_secure_handler()
        
        # Ensure log directory exists
        self.log_dir.mkdir(exist_ok=True)
        
        # Initialize application monitor
        self.monitor = ApplicationMonitor()
        
        # Configure logging
        self._configure_logging()
    
    def _configure_logging(self):
        """Configure secure logging for the application."""
        # Create secure formatter
        formatter = SecureFormatter(
            fmt=LOGGING_CONFIG.get_log_format(),
            datefmt=LOGGING_CONFIG.get_date_format()
        )
        
        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(self.log_level)
        
        # Remove existing handlers
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        # Console handler (for development)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
        
        # File handler (rotating)
        log_file = self.log_dir / 'brain_tumor_detection.log'
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, 
            maxBytes=LOGGING_CONFIG.MAX_LOG_FILE_SIZE_MB * 1024 * 1024, 
            backupCount=LOGGING_CONFIG.MAX_LOG_BACKUP_COUNT
        )
        file_handler.setLevel(self.log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        
        # Error file handler (errors only)
        error_log_file = self.log_dir / 'errors.log'
        error_handler = logging.handlers.RotatingFileHandler(
            error_log_file, 
            maxBytes=LOGGING_CONFIG.MAX_ERROR_LOG_SIZE_MB * 1024 * 1024, 
            backupCount=LOGGING_CONFIG.MAX_ERROR_BACKUP_COUNT
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        root_logger.addHandler(error_handler)
        
        # Set secure permissions on log files
        if LOGGING_CONFIG.ENABLE_SECURE_DELETION:
            try:
                log_file.chmod(LOGGING_CONFIG.LOG_FILE_PERMISSIONS)
                error_log_file.chmod(LOGGING_CONFIG.LOG_FILE_PERMISSIONS)
            except Exception:
                pass  # Ignore permission errors on some systems
        
        # Configure specific loggers
        self._configure_module_loggers()
        
        # Log initialization
        logger = logging.getLogger(__name__)
        logger.info("Secure logging initialized")
    
    def _configure_module_loggers(self):
        """Configure logging for specific modules."""
        # Suppress noisy third-party loggers
        logging.getLogger('PIL').setLevel(logging.WARNING)
        logging.getLogger('tensorflow').setLevel(logging.ERROR)
        logging.getLogger('streamlit').setLevel(logging.WARNING)
        
        # Configure application module loggers
        app_modules = [
            'src.image_processor',
            'src.classification_engine',
            'src.security_handler',
            'src.error_handler',
            'src.main'
        ]
        
        for module_name in app_modules:
            logger = logging.getLogger(module_name)
            logger.setLevel(self.log_level)
    
    def get_monitor(self) -> ApplicationMonitor:
        """Get the application monitor instance."""
        return self.monitor
    
    def cleanup_old_logs(self, max_age_days: int = None):
        """Clean up old log files."""
        max_age = max_age_days or LOGGING_CONFIG.LOG_RETENTION_DAYS
        
        try:
            cutoff_time = datetime.now().timestamp() - (max_age * 24 * 3600)
            
            for log_file in self.log_dir.glob('*.log*'):
                if log_file.stat().st_mtime < cutoff_time:
                    log_file.unlink()
                    logging.getLogger(__name__).info(f"Cleaned up old log file: {log_file.name}")
        
        except Exception as e:
            logging.getLogger(__name__).error(f"Failed to cleanup old logs: {e}")


# Global log manager instance
_log_manager: Optional[SecureLogManager] = None

def initialize_secure_logging(log_level: str = 'INFO', log_dir: Optional[Path] = None) -> SecureLogManager:
    """
    Initialize secure logging for the application.
    
    Args:
        log_level: Logging level
        log_dir: Directory for log files
        
    Returns:
        SecureLogManager: Configured log manager
    """
    global _log_manager
    if _log_manager is None:
        _log_manager = SecureLogManager(log_level, log_dir)
    return _log_manager

def get_log_manager() -> Optional[SecureLogManager]:
    """Get the global log manager instance."""
    return _log_manager

def get_app_monitor() -> Optional[ApplicationMonitor]:
    """Get the application monitor instance."""
    if _log_manager:
        return _log_manager.get_monitor()
    return None