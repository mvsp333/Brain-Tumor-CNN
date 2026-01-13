"""
Tests for the ClassificationEngine and ModelLoader components.
"""

import pytest
import numpy as np
import tempfile
import os
from unittest.mock import Mock, patch
from pathlib import Path

from src.classification_engine import ClassificationEngine
from src.model_loader import ModelLoader
from src.models import ModelConfig


class TestClassificationEngine:
    """Test cases for ClassificationEngine class."""
    
    def test_initialization(self):
        """Test ClassificationEngine initialization."""
        engine = ClassificationEngine()
        
        assert engine.model is None
        assert not engine.is_loaded
        assert engine.prediction_count == 0
        assert engine.total_prediction_time == 0.0
    
    def test_initialization_with_custom_path(self):
        """Test ClassificationEngine initialization with custom model path."""
        custom_path = "custom/model/path.h5"
        engine = ClassificationEngine(model_path=custom_path)
        
        assert engine.model_path == custom_path
        assert not engine.is_loaded
    
    def test_load_model_file_not_found(self):
        """Test load_model with non-existent file."""
        engine = ClassificationEngine(model_path="nonexistent/model.h5")
        result = engine.load_model()
        
        assert not result
        assert not engine.is_loaded
        assert engine.model is None
    
    def test_predict_without_loaded_model(self):
        """Test predict method when model is not loaded."""
        engine = ClassificationEngine()
        dummy_image = np.random.rand(224, 224, 3)
        
        with pytest.raises(RuntimeError, match="Model not loaded"):
            engine.predict(dummy_image)
    
    def test_predict_invalid_input_shape(self):
        """Test predict method with invalid input shape."""
        engine = ClassificationEngine()
        engine.is_loaded = True
        engine.model = Mock()
        
        invalid_image = np.random.rand(100, 100, 3)  # Wrong size
        
        with pytest.raises(ValueError, match="Invalid input shape"):
            engine.predict(invalid_image)
    
    def test_get_top_prediction(self):
        """Test get_top_prediction method."""
        engine = ClassificationEngine()
        predictions = {
            'glioma': 0.1,
            'meningioma': 0.7,
            'notumor': 0.1,
            'pituitary': 0.1
        }
        
        top_class, top_confidence = engine.get_top_prediction(predictions)
        
        assert top_class == 'meningioma'
        assert top_confidence == 0.7
    
    def test_get_top_prediction_empty_dict(self):
        """Test get_top_prediction with empty predictions."""
        engine = ClassificationEngine()
        
        with pytest.raises(ValueError, match="Predictions dictionary is empty"):
            engine.get_top_prediction({})
    
    def test_performance_stats_initial(self):
        """Test performance stats when no predictions have been made."""
        engine = ClassificationEngine()
        stats = engine.get_performance_stats()
        
        assert stats['total_predictions'] == 0
        assert stats['total_prediction_time'] == 0.0
        assert stats['average_prediction_time'] == 0.0
        assert stats['model_load_time'] == 0.0
        assert not stats['is_model_loaded']
    
    def test_reset_performance_stats(self):
        """Test resetting performance statistics."""
        engine = ClassificationEngine()
        engine.prediction_count = 5
        engine.total_prediction_time = 10.0
        
        engine.reset_performance_stats()
        
        assert engine.prediction_count == 0
        assert engine.total_prediction_time == 0.0


class TestModelLoader:
    """Test cases for ModelLoader class."""
    
    def test_get_model_info_nonexistent_file(self):
        """Test get_model_info with non-existent file."""
        info = ModelLoader.get_model_info("nonexistent/model.h5")
        
        assert not info['exists']
        assert 'error' in info
    
    def test_validate_model_architecture_none_model(self):
        """Test _validate_model_architecture with None model."""
        result = ModelLoader._validate_model_architecture(None)
        assert not result
    
    @patch('src.model_loader.Path')
    def test_get_model_info_existing_file(self, mock_path):
        """Test get_model_info with existing file."""
        # Mock file stats
        mock_stat = Mock()
        mock_stat.st_size = 1024 * 1024  # 1 MB
        mock_stat.st_mtime = 1234567890
        
        mock_file = Mock()
        mock_file.exists.return_value = True
        mock_file.stat.return_value = mock_stat
        mock_file.absolute.return_value = Path("/absolute/path/model.h5")
        mock_file.name = "model.h5"
        
        mock_path.return_value = mock_file
        
        info = ModelLoader.get_model_info("test/model.h5")
        
        assert info['exists']
        assert info['file_size_mb'] == 1.0
        assert info['modified_time'] == 1234567890
        assert info['file_name'] == "model.h5"


if __name__ == "__main__":
    pytest.main([__file__])