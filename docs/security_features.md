# Security and Privacy Features

## Overview

This document describes the security and privacy features implemented in the Brain Tumor Detection system to ensure secure data handling and compliance with privacy best practices.

## Features Implemented

### 1. Secure Data Handling (`src/security_handler.py`)

#### SecureDataHandler Class
- **Temporary File Management**: Automatic creation and cleanup of temporary files with secure permissions (0o600)
- **In-Memory Processing**: Prioritizes in-memory processing to avoid persistent storage
- **Secure Deletion**: Overwrites file content before deletion (3-pass random data overwrite)
- **Session Tracking**: Monitors session duration and temporary resource usage
- **Context Managers**: Provides secure temporary file contexts for safe resource management

#### PrivacyNoticeManager Class
- **Privacy Notices**: Comprehensive privacy notices explaining data handling practices
- **Compliance Statements**: Medical data compliance information
- **Data Handling Summary**: Brief overview of privacy protections

### 2. Secure Logging (`src/secure_logging.py`)

#### SecureFormatter Class
- **Data Sanitization**: Automatically redacts sensitive image data from log messages
- **Privacy Hashing**: Replaces sensitive data with privacy-safe hashes
- **Pattern Matching**: Identifies and sanitizes sensitive patterns in log data
- **Session Integration**: Includes session IDs for tracking without exposing sensitive data

#### ApplicationMonitor Class
- **Upload Tracking**: Monitors image upload events with privacy-safe logging
- **Prediction Metrics**: Tracks processing times and success rates
- **Error Monitoring**: Categorizes and tracks error types
- **Performance Analytics**: Provides insights without exposing sensitive data

#### SecureLogManager Class
- **Rotating Logs**: Configurable log rotation with size limits
- **Secure Permissions**: Restricts log file access (owner read/write only)
- **Multiple Handlers**: Separate handlers for general logs and error logs
- **Automatic Cleanup**: Removes old log files based on retention policies

### 3. Configuration (`config/logging_config.py`)

#### LoggingConfig Class
- **Environment Variables**: Configurable via environment variables
- **Security Settings**: Secure deletion, file permissions, data redaction
- **Retention Policies**: Configurable log retention periods
- **Monitoring Settings**: Metrics logging intervals and options

## Privacy Compliance

### Data Handling Principles
1. **Minimal Collection**: Only MRI images are processed, no personal information
2. **Temporary Processing**: Images processed in memory when possible
3. **Automatic Cleanup**: All temporary files deleted immediately after processing
4. **No Persistence**: No image data stored permanently
5. **Secure Deletion**: Files overwritten before deletion

### Privacy Notices
- **Transparent Communication**: Clear explanation of data handling practices
- **User Rights**: Information about user control over their data
- **Compliance Information**: Medical data handling best practices
- **Contact Information**: Support for privacy-related questions

### Logging Privacy
- **Data Redaction**: Sensitive image data automatically removed from logs
- **Privacy Hashing**: Sensitive identifiers replaced with privacy-safe hashes
- **Secure Storage**: Log files protected with restricted permissions
- **Retention Limits**: Automatic cleanup of old log files

## Security Features

### File Security
- **Secure Permissions**: Temporary files created with owner-only access (0o600)
- **Secure Deletion**: Multi-pass overwriting before file deletion
- **Context Management**: Automatic cleanup using Python context managers
- **Resource Tracking**: Monitoring of all temporary resources

### Session Security
- **Session Isolation**: Each session tracked independently
- **Resource Monitoring**: Tracking of temporary files and directories
- **Automatic Cleanup**: Resources cleaned up on session end or application exit
- **Compliance Checking**: Validation of data retention policies

### Monitoring Security
- **Privacy-Safe Logging**: No sensitive data in log files
- **Error Tracking**: Secure error monitoring without data exposure
- **Performance Metrics**: System monitoring without privacy violations
- **Audit Trail**: Secure logging for compliance and debugging

## Usage Examples

### Secure File Processing
```python
from src.security_handler import get_secure_handler

handler = get_secure_handler()

# Use secure temporary file
with handler.secure_temp_file_context(suffix='.jpg') as temp_file:
    # Process file securely
    # File automatically cleaned up on exit
    pass
```

### Privacy-Safe Logging
```python
from src.secure_logging import get_app_monitor

monitor = get_app_monitor()

# Log upload without exposing sensitive data
monitor.log_upload(filename, file_size, success=True)

# Log prediction with privacy protection
monitor.log_prediction(processing_time, prediction, confidence)
```

### Privacy Notice Display
```python
from src.security_handler import PrivacyNoticeManager

privacy = PrivacyNoticeManager()
notice = privacy.get_privacy_notice()
summary = privacy.get_data_handling_summary()
```

## Configuration

### Environment Variables
- `LOG_LEVEL`: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- `LOG_DIR`: Directory for log files
- `LOG_RETENTION_DAYS`: Number of days to keep log files
- `ENABLE_SECURE_DELETION`: Enable secure file deletion (true/false)
- `HASH_SENSITIVE_DATA`: Enable data hashing in logs (true/false)

### Default Settings
- Log Level: INFO
- Log Retention: 30 days
- Secure Deletion: Enabled
- Data Hashing: Enabled
- File Permissions: 0o600 (owner read/write only)

## Compliance

This implementation follows privacy-by-design principles and includes:

- **Data Minimization**: Only necessary data is processed
- **Purpose Limitation**: Data used only for tumor detection
- **Storage Limitation**: No permanent data storage
- **Security**: Appropriate technical measures for data protection
- **Transparency**: Clear privacy notices and data handling information
- **Accountability**: Comprehensive logging and monitoring

## Requirements Validation

### Requirement 6.1: No Permanent Storage
✅ **Implemented**: Images processed in memory, temporary files automatically deleted

### Requirement 6.2: Automatic Cleanup
✅ **Implemented**: Secure cleanup of temporary files after processing

### Requirement 6.3: Secure Logging
✅ **Implemented**: Logging excludes sensitive image data, uses privacy-safe hashes

### Requirement 6.4: Privacy Notices
✅ **Implemented**: Comprehensive privacy notices about data handling

### Requirement 6.5: In-Memory Processing
✅ **Implemented**: Classification engine processes images in memory without persistent storage