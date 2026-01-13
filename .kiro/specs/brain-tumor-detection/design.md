# Design Document

## Overview

The Brain Tumor Detection system is a web-based application that leverages Convolutional Neural Networks (CNN) to classify brain tumors from MRI scans. The system consists of a Streamlit frontend for user interaction and a Python backend for model inference. The architecture follows a modular design with clear separation between the presentation layer, business logic, and data processing components.

The system processes MRI images through a trained CNN model to classify them into four categories: glioma, meningioma, no tumor, and pituitary tumor. Based on recent research, we'll implement a custom CNN architecture optimized for medical image classification, incorporating techniques like batch normalization, dropout layers, and data augmentation to achieve high accuracy.

## Architecture

### System Architecture

```mermaid
graph TB
    subgraph "Frontend Layer"
        UI[Streamlit Web Interface]
        UP[Image Upload Component]
        RD[Results Display Component]
    end
    
    subgraph "Backend Layer"
        API[Streamlit Backend API]
        IP[Image Processor]
        CE[Classification Engine]
        ML[Model Loader]
    end
    
    subgraph "Model Layer"
        CNN[CNN Model]
        MW[Model Weights]
    end
    
    subgraph "Data Layer"
        TD[Training Data]
        TMP[Temporary Storage]
    end
    
    UI --> UP
    UI --> RD
    UP --> API
    API --> IP
    IP --> CE
    CE --> ML
    ML --> CNN
    CNN --> MW
    
    TD --> CNN
    IP --> TMP
```

### Component Architecture

The system follows a layered architecture pattern:

1. **Presentation Layer**: Streamlit frontend handling user interactions
2. **Service Layer**: Business logic for image processing and classification
3. **Model Layer**: CNN model and inference engine
4. **Data Layer**: Temporary storage and model persistence

## Components and Interfaces

### Frontend Components

#### Streamlit Web Interface
- **Purpose**: Main user interface for the application
- **Responsibilities**: 
  - Render upload interface
  - Display classification results
  - Handle user interactions
  - Manage application state
- **Key Methods**:
  - `render_upload_section()`: Display file upload widget
  - `render_results_section()`: Show classification results
  - `render_sidebar()`: Display application information

#### Image Upload Component
- **Purpose**: Handle MRI image file uploads
- **Responsibilities**:
  - Validate file formats (JPG, PNG, JPEG)
  - Check file size limits
  - Display uploaded image preview
- **Interface**:
  ```python
  def upload_image() -> Optional[PIL.Image]:
      """Upload and validate MRI image file"""
  ```

#### Results Display Component
- **Purpose**: Present classification results to users
- **Responsibilities**:
  - Show predicted tumor type
  - Display confidence scores for all categories
  - Render visual indicators (progress bars, charts)
- **Interface**:
  ```python
  def display_results(predictions: Dict[str, float], image: PIL.Image) -> None:
      """Display classification results with confidence scores"""
  ```

### Backend Components

#### Image Processor
- **Purpose**: Preprocess MRI images for CNN input
- **Responsibilities**:
  - Resize images to model input dimensions (224x224)
  - Normalize pixel values
  - Apply preprocessing transformations
  - Handle grayscale/RGB conversion
- **Interface**:
  ```python
  class ImageProcessor:
      def preprocess_image(self, image: PIL.Image) -> np.ndarray:
          """Preprocess image for model input"""
      
      def validate_image(self, image: PIL.Image) -> bool:
          """Validate image format and properties"""
  ```

#### Classification Engine
- **Purpose**: Perform tumor classification using the CNN model
- **Responsibilities**:
  - Load trained model weights
  - Execute model inference
  - Post-process predictions
  - Return confidence scores
- **Interface**:
  ```python
  class ClassificationEngine:
      def __init__(self, model_path: str):
          """Initialize with trained model"""
      
      def predict(self, processed_image: np.ndarray) -> Dict[str, float]:
          """Classify tumor type and return confidence scores"""
      
      def get_top_prediction(self, predictions: Dict[str, float]) -> Tuple[str, float]:
          """Get highest confidence prediction"""
  ```

#### Model Loader
- **Purpose**: Manage CNN model loading and caching
- **Responsibilities**:
  - Load model architecture and weights
  - Cache model in memory for performance
  - Handle model initialization
- **Interface**:
  ```python
  class ModelLoader:
      @staticmethod
      @st.cache_resource
      def load_model(model_path: str) -> tf.keras.Model:
          """Load and cache CNN model"""
  ```

### Model Components

#### CNN Architecture
Based on research findings, the CNN will use a custom architecture optimized for medical image classification:

- **Input Layer**: 224x224x3 (RGB images)
- **Convolutional Blocks**: 
  - 4 convolutional blocks with increasing filter sizes (32, 64, 128, 256)
  - Each block contains: Conv2D → BatchNormalization → ReLU → MaxPooling2D
- **Regularization**: Dropout layers (0.25, 0.5) to prevent overfitting
- **Classification Head**: 
  - Global Average Pooling
  - Dense layer (512 units) with ReLU
  - Dropout (0.5)
  - Output layer (4 units) with Softmax activation

```python
def create_cnn_model() -> tf.keras.Model:
    """Create custom CNN architecture for brain tumor classification"""
    model = tf.keras.Sequential([
        # Input layer
        tf.keras.layers.Input(shape=(224, 224, 3)),
        
        # Block 1
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Block 2
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Block 3
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Block 4
        tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.25),
        
        # Classification head
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(4, activation='softmax')
    ])
    return model
```

## Data Models

### Image Data Model
```python
@dataclass
class ImageData:
    """Represents an uploaded MRI image"""
    image: PIL.Image
    filename: str
    size: Tuple[int, int]
    format: str
    upload_time: datetime
    
    def is_valid(self) -> bool:
        """Check if image meets validation criteria"""
        return (
            self.format.lower() in ['jpg', 'jpeg', 'png'] and
            self.size[0] >= 100 and self.size[1] >= 100 and
            self.image.mode in ['RGB', 'L']
        )
```

### Prediction Result Model
```python
@dataclass
class PredictionResult:
    """Represents classification results"""
    predictions: Dict[str, float]  # {class_name: confidence_score}
    top_prediction: str
    top_confidence: float
    processing_time: float
    timestamp: datetime
    
    @property
    def sorted_predictions(self) -> List[Tuple[str, float]]:
        """Get predictions sorted by confidence score"""
        return sorted(self.predictions.items(), key=lambda x: x[1], reverse=True)
```

### Model Configuration
```python
@dataclass
class ModelConfig:
    """Configuration for CNN model"""
    input_shape: Tuple[int, int, int] = (224, 224, 3)
    num_classes: int = 4
    class_names: List[str] = field(default_factory=lambda: [
        'glioma', 'meningioma', 'notumor', 'pituitary'
    ])
    model_path: str = 'models/brain_tumor_cnn.h5'
    preprocessing_params: Dict[str, Any] = field(default_factory=lambda: {
        'rescale': 1.0/255.0,
        'target_size': (224, 224)
    })
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property Reflection

After analyzing the acceptance criteria, several properties can be consolidated to eliminate redundancy:
- Image validation properties (1.1, 1.2) can be combined into a comprehensive validation property
- UI display properties (1.5, 2.3, 2.4) can be consolidated into a results display property  
- Error handling properties (1.3, 5.3) can be combined into a unified error handling property
- Data cleanup properties (6.1, 6.2, 6.5) can be merged into a comprehensive data security property

### Core Properties

**Property 1: Image Format Validation**
*For any* uploaded file, the system should accept it if and only if it has a valid image format (JPG, PNG, JPEG) and meets size requirements
**Validates: Requirements 1.1, 1.2**

**Property 2: Image Preprocessing Consistency**
*For any* valid image input, the Image_Processor should always produce a normalized array of shape (224, 224, 3) with pixel values in range [0, 1]
**Validates: Requirements 1.4**

**Property 3: Classification Output Structure**
*For any* preprocessed image, the CNN_Model should return exactly four confidence scores that sum to 1.0, with each score representing one of the four tumor categories
**Validates: Requirements 2.1, 2.2**

**Property 4: Results Display Completeness**
*For any* classification result, the Web_Interface should display the top prediction, all four confidence scores, and the uploaded image
**Validates: Requirements 1.5, 2.3, 2.4**

**Property 5: Error Handling Consistency**
*For any* invalid input or error condition, the Web_Interface should display a clear, descriptive error message without crashing
**Validates: Requirements 1.3, 5.3**

**Property 6: Processing Performance**
*For any* valid MRI image, the Classification_Engine should complete processing within 10 seconds
**Validates: Requirements 5.1**

**Property 7: Training Data Consistency**
*For any* training dataset, the Training_Pipeline should preprocess all images using identical transformations and maintain consistent data splits
**Validates: Requirements 3.1, 3.2**

**Property 8: Model Persistence**
*For any* completed training session, the Training_Pipeline should save model weights and generate evaluation metrics
**Validates: Requirements 3.3, 3.4**

**Property 9: UI State Management**
*For any* sequence of image uploads, the Web_Interface should maintain prediction history and display appropriate loading indicators
**Validates: Requirements 4.3, 5.4**

**Property 10: Data Security Compliance**
*For any* image processing operation, the system should handle data in memory only, clear temporary files after processing, and avoid logging sensitive image data
**Validates: Requirements 6.1, 6.2, 6.3, 6.5**

## Error Handling

### Error Categories

#### Input Validation Errors
- **Invalid File Format**: Display user-friendly message suggesting supported formats
- **File Size Limits**: Show clear size restrictions and current file size
- **Corrupted Images**: Provide guidance on image quality requirements
- **Missing Files**: Handle empty uploads gracefully

#### Model Inference Errors
- **Model Loading Failures**: Display fallback message and retry options
- **Prediction Errors**: Log technical details while showing user-friendly error
- **Memory Issues**: Implement graceful degradation for large images
- **Timeout Errors**: Provide progress indicators and timeout warnings

#### System Errors
- **Network Issues**: Handle connectivity problems during model loading
- **Storage Errors**: Manage temporary file creation failures
- **Concurrency Issues**: Queue requests when system is busy

### Error Handling Strategy

```python
class ErrorHandler:
    """Centralized error handling for the application"""
    
    @staticmethod
    def handle_upload_error(error: Exception) -> str:
        """Convert upload errors to user-friendly messages"""
        if isinstance(error, ValueError):
            return "Invalid image format. Please upload JPG, PNG, or JPEG files."
        elif isinstance(error, MemoryError):
            return "Image file is too large. Please use images smaller than 10MB."
        else:
            return "Upload failed. Please try again with a different image."
    
    @staticmethod
    def handle_prediction_error(error: Exception) -> str:
        """Handle model prediction errors"""
        if isinstance(error, tf.errors.ResourceExhaustedError):
            return "System is busy. Please try again in a moment."
        elif isinstance(error, FileNotFoundError):
            return "Model not found. Please contact system administrator."
        else:
            return "Prediction failed. Please try uploading a different image."
```

## Testing Strategy

### Dual Testing Approach

The system will employ both unit testing and property-based testing to ensure comprehensive coverage:

**Unit Tests**: Focus on specific examples, edge cases, and integration points
- Test specific image formats and sizes
- Verify model loading with known weights
- Test UI component rendering with sample data
- Validate error handling with specific error conditions

**Property-Based Tests**: Verify universal properties across all inputs
- Generate random images to test preprocessing consistency
- Create various file formats to test validation logic
- Test classification output structure with random model outputs
- Verify error handling with randomly generated invalid inputs

### Property-Based Testing Configuration

The system will use Hypothesis for Python property-based testing with the following configuration:
- **Minimum 100 iterations** per property test to ensure thorough coverage
- **Custom generators** for medical images, file formats, and model outputs
- **Shrinking strategies** to find minimal failing examples
- **Test tagging** format: **Feature: brain-tumor-detection, Property {number}: {property_text}**

### Testing Framework Setup

```python
# Testing dependencies
import pytest
import hypothesis
from hypothesis import given, strategies as st
import numpy as np
from PIL import Image
import tensorflow as tf

# Custom strategies for medical image testing
@st.composite
def medical_image_strategy(draw):
    """Generate realistic medical image data"""
    width = draw(st.integers(min_value=100, max_value=1000))
    height = draw(st.integers(min_value=100, max_value=1000))
    channels = draw(st.sampled_from([1, 3]))  # Grayscale or RGB
    
    # Generate realistic pixel values
    pixels = draw(st.lists(
        st.integers(min_value=0, max_value=255),
        min_size=width * height * channels,
        max_size=width * height * channels
    ))
    
    return np.array(pixels).reshape((height, width, channels))

@st.composite
def file_format_strategy(draw):
    """Generate various file formats for testing"""
    valid_formats = ['jpg', 'jpeg', 'png']
    invalid_formats = ['gif', 'bmp', 'tiff', 'pdf', 'txt']
    
    is_valid = draw(st.booleans())
    if is_valid:
        return draw(st.sampled_from(valid_formats))
    else:
        return draw(st.sampled_from(invalid_formats))
```

### Test Coverage Requirements

- **Unit Test Coverage**: Minimum 90% code coverage for all modules
- **Property Test Coverage**: All correctness properties must have corresponding property tests
- **Integration Tests**: End-to-end testing of image upload → classification → results display
- **Performance Tests**: Verify processing time requirements under various loads
- **Security Tests**: Validate data handling and privacy compliance

### Continuous Testing

- **Pre-commit hooks**: Run unit tests and linting before code commits
- **CI/CD pipeline**: Execute full test suite on pull requests
- **Model validation**: Automated testing of model accuracy on held-out test set
- **Performance monitoring**: Track inference time and memory usage in production