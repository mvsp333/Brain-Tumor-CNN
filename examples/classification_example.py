"""
Example usage of the ClassificationEngine and ModelLoader components.

This example demonstrates how to use the classification engine to load a model
and perform predictions on MRI images.
"""

import numpy as np
import logging
from pathlib import Path

from src.classification_engine import ClassificationEngine
from src.model_loader import ModelLoader
from src.models import ModelConfig

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_classification_workflow():
    """
    Demonstrate the complete classification workflow.
    """
    print("=== Brain Tumor Classification Example ===\n")
    
    # 1. Initialize the classification engine
    print("1. Initializing Classification Engine...")
    engine = ClassificationEngine()
    
    # 2. Load the model (this would normally load from a real model file)
    print("2. Loading model...")
    # Note: In a real scenario, you would have a trained model file
    # For this example, we'll simulate the workflow without a real model
    
    model_path = "models/brain_tumor_cnn.h5"
    if not Path(model_path).exists():
        print(f"   Model file not found at {model_path}")
        print("   This is expected for the example - in production you would have a trained model")
        return
    
    success = engine.load_model()
    if not success:
        print("   Failed to load model")
        return
    
    print(f"   Model loaded successfully!")
    
    # 3. Create a sample preprocessed image (normally from ImageProcessor)
    print("3. Creating sample preprocessed image...")
    sample_image = np.random.rand(224, 224, 3).astype(np.float32)
    print(f"   Sample image shape: {sample_image.shape}")
    
    # 4. Perform prediction
    print("4. Performing classification...")
    try:
        result = engine.create_prediction_result(sample_image)
        
        print(f"   Top prediction: {result.top_prediction}")
        print(f"   Confidence: {result.top_confidence:.2%}")
        print(f"   Processing time: {result.processing_time:.3f} seconds")
        
        print("\n   All predictions:")
        for class_name, confidence in result.sorted_predictions:
            print(f"     {class_name}: {confidence:.2%}")
            
    except Exception as e:
        print(f"   Prediction failed: {e}")
    
    # 5. Show performance statistics
    print("\n5. Performance Statistics:")
    stats = engine.get_performance_stats()
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.3f}")
        else:
            print(f"   {key}: {value}")


def example_model_loader_usage():
    """
    Demonstrate ModelLoader usage with caching.
    """
    print("\n=== Model Loader Example ===\n")
    
    # Note: This example shows the API, but won't work without Streamlit context
    print("1. Model Loader provides cached model loading for Streamlit apps")
    print("2. Key features:")
    print("   - @st.cache_resource decorator for efficient caching")
    print("   - Automatic model validation")
    print("   - Error handling with user-friendly messages")
    print("   - Model information retrieval")
    
    # Show model info functionality (this works without Streamlit)
    model_path = "models/brain_tumor_cnn.h5"
    print(f"\n3. Getting model info for: {model_path}")
    
    info = ModelLoader.get_model_info(model_path)
    print("   Model info:")
    for key, value in info.items():
        print(f"     {key}: {value}")


def example_error_handling():
    """
    Demonstrate error handling capabilities.
    """
    print("\n=== Error Handling Example ===\n")
    
    # 1. Test with invalid model path
    print("1. Testing with invalid model path...")
    engine = ClassificationEngine(model_path="invalid/path.h5")
    success = engine.load_model()
    print(f"   Load result: {success}")
    
    # 2. Test prediction without loaded model
    print("2. Testing prediction without loaded model...")
    try:
        dummy_image = np.random.rand(224, 224, 3)
        engine.predict(dummy_image)
    except RuntimeError as e:
        print(f"   Expected error caught: {e}")
    
    # 3. Test with invalid input shape
    print("3. Testing with invalid input shape...")
    engine.is_loaded = True  # Simulate loaded model
    engine.model = "dummy"   # Simulate model object
    
    try:
        invalid_image = np.random.rand(100, 100, 3)  # Wrong size
        engine.predict(invalid_image)
    except ValueError as e:
        print(f"   Expected error caught: {e}")


if __name__ == "__main__":
    example_classification_workflow()
    example_model_loader_usage()
    example_error_handling()
    
    print("\n=== Example Complete ===")
    print("The ClassificationEngine and ModelLoader are ready for integration!")