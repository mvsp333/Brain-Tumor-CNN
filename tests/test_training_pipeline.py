"""
Tests for the training pipeline components.
"""

import pytest
import numpy as np
import tempfile
import shutil
from pathlib import Path
from PIL import Image
import os

from src.training_pipeline import TrainingDataLoader, ModelTrainer, TrainingPipeline
from src.error_handler import ErrorHandler


class TestTrainingDataLoader:
    """Test cases for TrainingDataLoader class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.error_handler = ErrorHandler()
        
        # Create temporary directory structure for testing
        self.temp_dir = Path(tempfile.mkdtemp())
        self.training_dir = self.temp_dir / "Training"
        
        # Create class directories
        class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
        for class_name in class_names:
            class_dir = self.training_dir / class_name
            class_dir.mkdir(parents=True)
            
            # Create dummy images for each class
            for i in range(5):
                img = Image.new('RGB', (224, 224), color=(i*50, i*50, i*50))
                img.save(class_dir / f"test_image_{i}.jpg")
    
    def teardown_method(self):
        """Clean up test fixtures."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def test_init_with_valid_directory(self):
        """Test initialization with valid training directory."""
        loader = TrainingDataLoader(str(self.training_dir), self.error_handler)
        assert loader.data_dir == self.training_dir
        assert loader.class_names == ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    def test_init_with_invalid_directory(self):
        """Test initialization with invalid training directory."""
        invalid_dir = self.temp_dir / "nonexistent"
        with pytest.raises(FileNotFoundError):
            TrainingDataLoader(str(invalid_dir), self.error_handler)
    
    def test_verify_data_structure(self):
        """Test data structure verification."""
        loader = TrainingDataLoader(str(self.training_dir), self.error_handler)
        class_counts = loader.verify_data_structure()
        
        assert isinstance(class_counts, dict)
        assert len(class_counts) == 4
        for class_name in ['glioma', 'meningioma', 'notumor', 'pituitary']:
            assert class_name in class_counts
            assert class_counts[class_name] >= 5  # At least 5 images per class
    
    def test_verify_data_structure_missing_class(self):
        """Test data structure verification with missing class directory."""
        # Remove one class directory
        shutil.rmtree(self.training_dir / "glioma")
        
        loader = TrainingDataLoader(str(self.training_dir), self.error_handler)
        with pytest.raises(ValueError, match="Missing class directory"):
            loader.verify_data_structure()
    
    def test_create_data_generators(self):
        """Test creation of data generators."""
        loader = TrainingDataLoader(str(self.training_dir), self.error_handler)
        train_gen, val_gen = loader.create_data_generators(validation_split=0.2)
        
        assert train_gen is not None
        assert val_gen is not None
        assert train_gen.batch_size == 32
        assert val_gen.batch_size == 32
        
        # Check that generators have samples
        assert train_gen.samples > 0
        assert val_gen.samples > 0
        
        # Check that total samples match expected (at least 20)
        total_samples = train_gen.samples + val_gen.samples
        assert total_samples >= 20  # At least 5 images * 4 classes
    
    def test_get_class_weights(self):
        """Test class weight calculation."""
        loader = TrainingDataLoader(str(self.training_dir), self.error_handler)
        class_weights = loader.get_class_weights()
        
        assert isinstance(class_weights, dict)
        assert len(class_weights) == 4
        
        # All classes have equal samples, so weights should be equal
        weights = list(class_weights.values())
        assert all(abs(w - weights[0]) < 0.001 for w in weights)


class TestModelTrainer:
    """Test cases for ModelTrainer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.error_handler = ErrorHandler()
        self.trainer = ModelTrainer(error_handler=self.error_handler)
    
    def test_init(self):
        """Test ModelTrainer initialization."""
        assert self.trainer.input_shape == (224, 224, 3)
        assert self.trainer.num_classes == 4
        assert self.trainer.class_names == ['glioma', 'meningioma', 'notumor', 'pituitary']
        assert self.trainer.model is None
    
    def test_create_model(self):
        """Test model creation."""
        model = self.trainer.create_model()
        
        assert model is not None
        assert self.trainer.model is not None
        assert model.input_shape == (None, 224, 224, 3)
        assert model.output_shape == (None, 4)
        
        # Check that model is compiled
        assert hasattr(model, 'optimizer')
        assert model.optimizer is not None
    
    def test_create_callbacks(self):
        """Test callback creation."""
        callbacks = self.trainer.create_callbacks("test_model")
        
        assert len(callbacks) == 3
        
        # Check callback types
        callback_types = [type(cb).__name__ for cb in callbacks]
        assert 'ModelCheckpoint' in callback_types
        assert 'EarlyStopping' in callback_types
        assert 'ReduceLROnPlateau' in callback_types


class TestTrainingPipeline:
    """Test cases for complete TrainingPipeline."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Create temporary directory structure for testing
        self.temp_dir = Path(tempfile.mkdtemp())
        self.training_dir = self.temp_dir / "Training"
        
        # Create minimal class directories with dummy images
        class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
        for class_name in class_names:
            class_dir = self.training_dir / class_name
            class_dir.mkdir(parents=True)
            
            # Create minimal dummy images for each class
            for i in range(3):  # Reduced for faster testing
                img = Image.new('RGB', (224, 224), color=(i*80, i*80, i*80))
                img.save(class_dir / f"test_image_{i}.jpg")
    
    def teardown_method(self):
        """Clean up test fixtures."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def test_init(self):
        """Test TrainingPipeline initialization."""
        pipeline = TrainingPipeline(str(self.training_dir))
        
        assert pipeline.data_loader is not None
        assert pipeline.trainer is not None
        assert not pipeline.is_trained
        assert pipeline.evaluation_results is None
    
    def test_get_training_summary_not_trained(self):
        """Test getting training summary before training."""
        pipeline = TrainingPipeline(str(self.training_dir))
        summary = pipeline.get_training_summary()
        
        assert summary['status'] == 'not_trained'
        assert 'message' in summary


if __name__ == "__main__":
    pytest.main([__file__])