# Training Pipeline Documentation

## Overview

The training pipeline for the Brain Tumor Detection system provides a complete solution for training CNN models to classify MRI brain scans into four categories: glioma, meningioma, no tumor, and pituitary tumor.

## Architecture

The training pipeline consists of three main components:

### 1. TrainingDataLoader
Handles data loading, preprocessing, and augmentation from the directory structure.

**Features:**
- Automatic data structure verification
- Data augmentation with rotation, shifting, zooming, and flipping
- Train/validation split with configurable ratio
- Class weight calculation for handling imbalanced datasets
- Batch processing with configurable batch sizes

### 2. ModelTrainer
Manages model creation, training, and evaluation with comprehensive monitoring.

**Features:**
- CNN model creation and compilation
- Training with callbacks (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau)
- Model evaluation with detailed metrics
- Training history visualization
- Confusion matrix generation
- Model saving with versioning

### 3. TrainingPipeline
Orchestrates the complete training workflow from data loading to model evaluation.

**Features:**
- End-to-end training automation
- Comprehensive result logging
- Training summary generation
- Error handling and recovery

## Data Structure Requirements

The training data must be organized in the following directory structure:

```
Training/
├── glioma/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── meningioma/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── notumor/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── pituitary/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

**Supported Image Formats:** JPG, JPEG, PNG
**Recommended Image Size:** 224x224 pixels (images will be automatically resized)

## Usage Examples

### Quick Start (Recommended)

```python
import sys
sys.path.append('src')

from training_pipeline import train_brain_tumor_model

# Train with default settings
results = train_brain_tumor_model(
    data_dir="Training",  # Path to training data
    epochs=50,           # Number of training epochs
    validation_split=0.2 # 20% for validation
)

print(f"Training completed! Accuracy: {results['final_accuracy']:.4f}")
print(f"Model saved to: {results['model_path']}")
```

### Advanced Usage with Custom Configuration

```python
import sys
sys.path.append('src')

from training_pipeline import TrainingPipeline

# Custom model configuration
model_config = {
    'epochs': 100,
    'learning_rate': 0.0001,
    'patience': 15
}

# Create pipeline
pipeline = TrainingPipeline(
    data_dir="Training",
    model_config=model_config
)

# Run training with custom settings
results = pipeline.run_complete_training(
    validation_split=0.25,    # 25% for validation
    use_class_weights=True    # Handle class imbalance
)

# Get detailed training summary
summary = pipeline.get_training_summary()
print("Training Summary:")
print(f"  Status: {summary['status']}")
print(f"  Accuracy: {summary['accuracy']:.4f}")
print(f"  Loss: {summary['loss']:.4f}")

# Per-class performance
for class_name, metrics in summary['class_performance'].items():
    print(f"  {class_name}:")
    print(f"    Precision: {metrics['precision']:.3f}")
    print(f"    Recall: {metrics['recall']:.3f}")
    print(f"    F1-Score: {metrics['f1_score']:.3f}")
```

### Data Loading Only

```python
import sys
sys.path.append('src')

from training_pipeline import TrainingDataLoader

# Create data loader
data_loader = TrainingDataLoader("Training")

# Verify data structure
class_counts = data_loader.verify_data_structure()
print(f"Class counts: {class_counts}")

# Create data generators
train_gen, val_gen = data_loader.create_data_generators(validation_split=0.2)
print(f"Training samples: {train_gen.samples}")
print(f"Validation samples: {val_gen.samples}")
```

## Configuration Options

### Model Configuration

```python
model_config = {
    'epochs': 50,              # Number of training epochs
    'learning_rate': 0.001,    # Learning rate for optimizer
    'patience': 10             # Early stopping patience
}
```

### Data Augmentation Parameters

The training pipeline uses the following data augmentation by default:

- **Rotation:** ±20 degrees
- **Width/Height Shift:** ±20%
- **Shear:** ±20%
- **Zoom:** ±20%
- **Horizontal Flip:** Enabled
- **Rescaling:** 1/255 (normalization)

### Training Parameters

- **Batch Size:** 32 (configurable)
- **Validation Split:** 0.2 (20% for validation)
- **Input Shape:** (224, 224, 3)
- **Number of Classes:** 4

## Output Files

After training, the pipeline generates several output files:

### Model Files
- `brain_tumor_cnn_final.h5` - Final trained model
- `brain_tumor_cnn_TIMESTAMP.h5` - Best model during training

### Results Directory
- `evaluation_results.json` - Detailed evaluation metrics
- `training_history.json` - Training history data
- `training_history.png` - Training/validation curves
- `confusion_matrix.png` - Confusion matrix visualization

### Example Results Structure
```
models/
├── brain_tumor_cnn_final.h5
├── brain_tumor_cnn_20240112_143022.h5
└── brain_tumor_cnn_results_20240112_143022/
    ├── evaluation_results.json
    ├── training_history.json
    ├── training_history.png
    └── confusion_matrix.png
```

## Performance Metrics

The training pipeline generates comprehensive evaluation metrics:

### Overall Metrics
- **Accuracy:** Overall classification accuracy
- **Loss:** Final validation loss
- **Training Time:** Total training duration

### Per-Class Metrics
- **Precision:** True positives / (True positives + False positives)
- **Recall:** True positives / (True positives + False negatives)
- **F1-Score:** Harmonic mean of precision and recall
- **Support:** Number of samples in each class

### Confusion Matrix
Visual representation of classification performance showing:
- True vs. predicted labels
- Classification errors by class
- Overall model performance patterns

## Requirements Compliance

The training pipeline satisfies the following requirements:

### Requirement 3.1: Data Preprocessing Consistency
- ✅ Consistent image preprocessing pipeline
- ✅ Standardized normalization and resizing
- ✅ Reproducible data augmentation

### Requirement 3.2: Train/Validation Split
- ✅ Configurable train/validation split
- ✅ Stratified sampling to maintain class distribution
- ✅ Separate data generators for training and validation

### Requirement 3.3: Model Saving
- ✅ Automatic model saving with versioning
- ✅ Best model checkpoint during training
- ✅ Final model export for deployment

### Requirement 3.4: Evaluation Metrics
- ✅ Comprehensive accuracy metrics
- ✅ Per-class performance analysis
- ✅ Confusion matrix generation
- ✅ Training history visualization

### Requirement 3.5: Retraining Support
- ✅ Configurable training parameters
- ✅ Resume training capability
- ✅ Model versioning and comparison

## Troubleshooting

### Common Issues

1. **ImportError: No module named 'src'**
   ```python
   import sys
   sys.path.append('src')  # Add this before importing
   ```

2. **FileNotFoundError: Training data directory not found**
   - Ensure the Training directory exists
   - Verify all class subdirectories are present
   - Check image file formats (JPG, JPEG, PNG)

3. **Low Training Accuracy**
   - Increase number of epochs
   - Adjust learning rate
   - Check data quality and labeling
   - Consider data augmentation parameters

4. **Out of Memory Errors**
   - Reduce batch size
   - Use smaller input image size
   - Enable mixed precision training

### Performance Optimization

1. **Faster Training**
   - Use GPU acceleration if available
   - Increase batch size (if memory allows)
   - Use mixed precision training
   - Optimize data loading pipeline

2. **Better Accuracy**
   - Increase training data
   - Fine-tune hyperparameters
   - Use transfer learning
   - Implement advanced augmentation

## Verification

To verify the training pipeline is working correctly:

```bash
python verify_training_pipeline.py
```

This script will:
- Check data directory structure
- Verify data loading capabilities
- Test model creation
- Validate all pipeline components

## Next Steps

After training a model:

1. **Model Evaluation:** Review the generated metrics and visualizations
2. **Model Integration:** Use the trained model with the classification engine
3. **Performance Tuning:** Adjust hyperparameters based on results
4. **Production Deployment:** Deploy the model using the main application

For more information, see the main project documentation and requirements.