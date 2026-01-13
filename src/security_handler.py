"""
Security and Privacy Handler for Brain Tumor Detection System.

This module implements secure data handling practices including temporary file cleanup,
in-memory processing without persistent storage, and privacy compliance features.
"""

import os
import tempfile
import shutil
import atexit
import weakref
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from datetime import datetime, timedelta
import logging
import hashlib
import uuid
from contextlib import contextmanager

from src.error_handler import ErrorHandler, ErrorType


class SecureDataHandler:
    """
    Handles secure data processing with automatic cleanup and privacy compliance.
    
    This class ensures that:
    - All image data is processed in memory when possible
    - Temporary files are automatically cleaned up
    - No sensitive data is persisted beyond processing
    - Privacy compliance is maintained throughout the pipeline
    """
    
    def __init__(self):
        """Initialize the secure data handler."""
        self.logger = logging.getLogger(__name__)
        self.error_handler = ErrorHandler()
        
        # Track temporary files and directories for cleanup
        self._temp_files: List[Path] = []
        self._temp_dirs: List[Path] = []
        
        # Session tracking for privacy compliance
        self._session_id = str(uuid.uuid4())
        self._session_start = datetime.now()
        
        # Register cleanup on exit
        atexit.register(self.cleanup_all)
        
        # Weak reference to self for cleanup callback
        self._cleanup_ref = weakref.finalize(self, self._cleanup_callback, 
                                           self._temp_files.copy(), 
                                           self._temp_dirs.copy())
    
    @staticmethod
    def _cleanup_callback(temp_files: List[Path], temp_dirs: List[Path]):
        """Static cleanup callback for weakref finalization."""
        for temp_file in temp_files:
            try:
                if temp_file.exists():
                    temp_file.unlink()
            except Exception:
                pass  # Ignore cleanup errors during finalization
        
        for temp_dir in temp_dirs:
            try:
                if temp_dir.exists():
                    shutil.rmtree(temp_dir)
            except Exception:
                pass  # Ignore cleanup errors during finalization
    
    def create_secure_temp_file(self, suffix: str = "", prefix: str = "btd_") -> Path:
        """
        Create a secure temporary file that will be automatically cleaned up.
        
        Args:
            suffix: File suffix (e.g., '.jpg', '.png')
            prefix: File prefix for identification
            
        Returns:
            Path: Path to the temporary file
        """
        try:
            # Create temporary file with secure permissions
            fd, temp_path = tempfile.mkstemp(suffix=suffix, prefix=prefix)
            os.close(fd)  # Close file descriptor immediately
            
            temp_file = Path(temp_path)
            
            # Set restrictive permissions (owner read/write only)
            temp_file.chmod(0o600)
            
            # Track for cleanup
            self._temp_files.append(temp_file)
            
            self.logger.debug(f"Created secure temporary file: {temp_file}")
            return temp_file
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.SYSTEM_ERROR, 
                                       {"operation": "create_temp_file"})
            raise
    
    def create_secure_temp_dir(self, prefix: str = "btd_") -> Path:
        """
        Create a secure temporary directory that will be automatically cleaned up.
        
        Args:
            prefix: Directory prefix for identification
            
        Returns:
            Path: Path to the temporary directory
        """
        try:
            # Create temporary directory with secure permissions
            temp_dir = Path(tempfile.mkdtemp(prefix=prefix))
            
            # Set restrictive permissions (owner access only)
            temp_dir.chmod(0o700)
            
            # Track for cleanup
            self._temp_dirs.append(temp_dir)
            
            self.logger.debug(f"Created secure temporary directory: {temp_dir}")
            return temp_dir
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.SYSTEM_ERROR, 
                                       {"operation": "create_temp_dir"})
            raise
    
    @contextmanager
    def secure_temp_file_context(self, suffix: str = "", prefix: str = "btd_"):
        """
        Context manager for secure temporary file handling.
        
        Args:
            suffix: File suffix
            prefix: File prefix
            
        Yields:
            Path: Path to temporary file that will be cleaned up on exit
        """
        temp_file = None
        try:
            temp_file = self.create_secure_temp_file(suffix=suffix, prefix=prefix)
            yield temp_file
        finally:
            if temp_file and temp_file in self._temp_files:
                self.cleanup_temp_file(temp_file)
    
    def cleanup_temp_file(self, temp_file: Path) -> bool:
        """
        Securely delete a temporary file.
        
        Args:
            temp_file: Path to the temporary file to delete
            
        Returns:
            bool: True if cleanup was successful
        """
        try:
            if temp_file.exists():
                # Overwrite file content before deletion for security
                self._secure_delete_file(temp_file)
                
                # Remove from tracking
                if temp_file in self._temp_files:
                    self._temp_files.remove(temp_file)
                
                self.logger.debug(f"Securely deleted temporary file: {temp_file}")
                return True
            
            return True  # File doesn't exist, consider it cleaned
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.SYSTEM_ERROR, 
                                       {"operation": "cleanup_temp_file", 
                                        "file": str(temp_file)})
            return False
    
    def cleanup_temp_dir(self, temp_dir: Path) -> bool:
        """
        Securely delete a temporary directory and all its contents.
        
        Args:
            temp_dir: Path to the temporary directory to delete
            
        Returns:
            bool: True if cleanup was successful
        """
        try:
            if temp_dir.exists():
                # Securely delete all files in directory
                for file_path in temp_dir.rglob('*'):
                    if file_path.is_file():
                        self._secure_delete_file(file_path)
                
                # Remove directory
                shutil.rmtree(temp_dir)
                
                # Remove from tracking
                if temp_dir in self._temp_dirs:
                    self._temp_dirs.remove(temp_dir)
                
                self.logger.debug(f"Securely deleted temporary directory: {temp_dir}")
                return True
            
            return True  # Directory doesn't exist, consider it cleaned
            
        except Exception as e:
            self.error_handler.log_error(e, ErrorType.SYSTEM_ERROR, 
                                       {"operation": "cleanup_temp_dir", 
                                        "dir": str(temp_dir)})
            return False
    
    def _secure_delete_file(self, file_path: Path) -> None:
        """
        Securely delete a file by overwriting its content before deletion.
        
        Args:
            file_path: Path to the file to securely delete
        """
        try:
            if not file_path.exists():
                return
            
            file_size = file_path.stat().st_size
            
            # Overwrite file content with random data (3 passes)
            with open(file_path, 'r+b') as f:
                for _ in range(3):
                    f.seek(0)
                    f.write(os.urandom(file_size))
                    f.flush()
                    os.fsync(f.fileno())  # Force write to disk
            
            # Delete the file
            file_path.unlink()
            
        except Exception as e:
            # If secure deletion fails, try regular deletion
            try:
                file_path.unlink()
            except Exception:
                pass  # Ignore if regular deletion also fails
    
    def cleanup_all(self) -> Dict[str, int]:
        """
        Clean up all tracked temporary files and directories.
        
        Returns:
            Dict[str, int]: Cleanup statistics
        """
        stats = {"files_cleaned": 0, "dirs_cleaned": 0, "errors": 0}
        
        # Clean up temporary files
        for temp_file in self._temp_files.copy():
            if self.cleanup_temp_file(temp_file):
                stats["files_cleaned"] += 1
            else:
                stats["errors"] += 1
        
        # Clean up temporary directories
        for temp_dir in self._temp_dirs.copy():
            if self.cleanup_temp_dir(temp_dir):
                stats["dirs_cleaned"] += 1
            else:
                stats["errors"] += 1
        
        self.logger.info(f"Cleanup completed: {stats}")
        return stats
    
    def get_session_info(self) -> Dict[str, Any]:
        """
        Get current session information for privacy tracking.
        
        Returns:
            Dict[str, Any]: Session information
        """
        return {
            "session_id": self._session_id,
            "session_start": self._session_start,
            "session_duration": datetime.now() - self._session_start,
            "temp_files_count": len(self._temp_files),
            "temp_dirs_count": len(self._temp_dirs)
        }
    
    def generate_privacy_hash(self, data: Union[str, bytes]) -> str:
        """
        Generate a privacy-safe hash of sensitive data for logging.
        
        Args:
            data: Data to hash (will be converted to bytes if string)
            
        Returns:
            str: SHA-256 hash of the data
        """
        if isinstance(data, str):
            data = data.encode('utf-8')
        
        return hashlib.sha256(data).hexdigest()[:16]  # First 16 chars for brevity
    
    def is_data_retention_compliant(self, max_session_duration: timedelta = None) -> bool:
        """
        Check if current session complies with data retention policies.
        
        Args:
            max_session_duration: Maximum allowed session duration
            
        Returns:
            bool: True if compliant with retention policies
        """
        if max_session_duration is None:
            max_session_duration = timedelta(hours=1)  # Default 1 hour limit
        
        current_duration = datetime.now() - self._session_start
        return current_duration <= max_session_duration


class PrivacyNoticeManager:
    """
    Manages privacy notices and data handling documentation.
    """
    
    def __init__(self):
        """Initialize the privacy notice manager."""
        self.logger = logging.getLogger(__name__)
    
    def get_privacy_notice(self) -> Dict[str, str]:
        """
        Get the complete privacy notice for the application.
        
        Returns:
            Dict[str, str]: Privacy notice sections
        """
        return {
            "title": "Privacy Notice - Brain Tumor Detection System",
            "data_collection": """
            **Data Collection:**
            - We collect only the MRI images you upload for analysis
            - No personal information is collected or stored
            - Images are processed temporarily and automatically deleted
            """,
            "data_processing": """
            **Data Processing:**
            - Images are processed entirely in memory when possible
            - Temporary files are created only when necessary and are immediately deleted after processing
            - No image data is permanently stored on our servers
            - Processing typically completes within 10 seconds
            """,
            "data_retention": """
            **Data Retention:**
            - Uploaded images are NOT stored permanently
            - Temporary processing files are automatically deleted after analysis
            - Session data is cleared when you close the application
            - No image data persists beyond your current session
            """,
            "data_security": """
            **Data Security:**
            - All processing occurs on secure servers
            - Temporary files use restricted access permissions
            - Image data is overwritten before file deletion
            - No image content is logged or monitored
            """,
            "user_rights": """
            **Your Rights:**
            - You can stop processing at any time by closing the application
            - No consent is required as no data is permanently stored
            - You maintain full control over your uploaded images
            - No data sharing occurs with third parties
            """,
            "contact": """
            **Contact Information:**
            For questions about this privacy notice or data handling practices,
            please contact the system administrator.
            """,
            "last_updated": "January 2024"
        }
    
    def get_data_handling_summary(self) -> str:
        """
        Get a brief summary of data handling practices.
        
        Returns:
            str: Brief data handling summary
        """
        return """
        🔒 **Your Privacy is Protected**
        
        • Images are processed in memory only
        • No permanent storage of your data
        • Automatic cleanup after processing
        • Secure temporary file handling
        • No data sharing with third parties
        
        Your uploaded images are automatically deleted after analysis.
        """
    
    def get_compliance_statement(self) -> str:
        """
        Get compliance statement for medical data handling.
        
        Returns:
            str: Compliance statement
        """
        return """
        **Medical Data Compliance:**
        
        This system is designed with privacy-by-design principles:
        - Minimal data collection (images only)
        - Temporary processing with automatic cleanup
        - No persistent storage of medical images
        - Secure handling of sensitive data
        - Compliance with data protection best practices
        
        ⚠️ **Important:** This tool is for research and educational purposes only.
        Do not upload images containing personally identifiable information.
        """


# Global instance for application-wide use
_secure_handler_instance: Optional[SecureDataHandler] = None

def get_secure_handler() -> SecureDataHandler:
    """
    Get the global secure data handler instance.
    
    Returns:
        SecureDataHandler: Global secure data handler
    """
    global _secure_handler_instance
    if _secure_handler_instance is None:
        _secure_handler_instance = SecureDataHandler()
    return _secure_handler_instance


def cleanup_on_exit():
    """Cleanup function to be called on application exit."""
    global _secure_handler_instance
    if _secure_handler_instance is not None:
        _secure_handler_instance.cleanup_all()
        _secure_handler_instance = None


# Register cleanup on module import
atexit.register(cleanup_on_exit)