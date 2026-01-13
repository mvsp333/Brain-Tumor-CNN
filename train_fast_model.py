#!/usr/bin/env python3
"""
Fast training script for brain tumor detection model using transfer learning.
"""

import os
import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))
sys.path.insert(0, str(Path(__file__).parent))

def train_fast_model():
    """Train a model quickly using transfer learning."""
    try:
        import tensorflow as tf
        from tensorflow.keras.applications import MobileNetV2
        from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
        from tensorflow.keras.models import Model
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        from tensorflow.keras.optimizers import Adam
        
        print("🧠 Fast Brain Tumor Model Training with Transfer Learning")
        print("=" * 60)
        
        # Configuration
        IMG_SIZE = (224, 224)
        BATCH_SIZE = 32
        EPOCHS = 5  # Fast training
        NUM_CLASSES = 4
        
        # Data directories
        train_dir = Path("Training")
        model_save_path = Path("models/brain_tumor_model.h5")
        
        # Ensure models directory exists
        model_save_path.parent.mkdir(exist_ok=True)
        
        print(f"📁 Training data directory: {train_dir}")
        print(f"💾 Model will be saved to: {model_save_path}")
        
        # Check if training data exists
        if not train_dir.exists():
            print("❌ Training directory not found!")
            return False
        
        # Count images in each class
        class_counts = {}
        for class_dir in train_dir.iterdir():
            if class_dir.is_dir():
                count = len(list(class_dir.glob("*.jpg"))) + len(list(class_dir.glob("*.png")))
                class_counts[class_dir.name] = count
                print(f"  {class_dir.name}: {count} images")
        
        total_images = sum(class_counts.values())
        print(f"📊 Total training images: {total_images}")
        
        if total_images == 0:
            print("❌ No training images found!")
            return False
        
        # Create data generators with less augmentation for speed
        print("\n🔄 Creating data generators...")
        
        train_datagen = ImageDataGenerator(
            rescale=1.0/255.0,
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            validation_split=0.2
        )
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation generator
        validation_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        print(f"✅ Training samples: {train_generator.samples}")
        print(f"✅ Validation samples: {validation_generator.samples}")
        print(f"✅ Class indices: {train_generator.class_indices}")
        
        # Create model with transfer learning
        print("\n🏗️  Creating model with MobileNetV2 transfer learning...")
        
        # Load pre-trained MobileNetV2
        base_model = MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model initially
        base_model.trainable = False
        
        # Add custom classification head
        inputs = tf.keras.Input(shape=(224, 224, 3))
        x = base_model(inputs, training=False)
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.2)(x)
        outputs = Dense(NUM_CLASSES, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Model created and compiled")
        print(f"📋 Model parameters: {model.count_params():,}")
        
        # Calculate steps
        steps_per_epoch = max(1, train_generator.samples // BATCH_SIZE)
        validation_steps = max(1, validation_generator.samples // BATCH_SIZE)
        
        print(f"📊 Steps per epoch: {steps_per_epoch}")
        print(f"📊 Validation steps: {validation_steps}")
        
        # Training callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=2,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=1,
                min_lr=1e-7
            )
        ]
        
        # Train the model
        print(f"\n🚀 Starting training for {EPOCHS} epochs...")
        
        history = model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=EPOCHS,
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
        
        # Fine-tune the model (unfreeze some layers)
        print("\n🔧 Fine-tuning model...")
        base_model.trainable = True
        
        # Fine-tune from this layer onwards
        fine_tune_at = 100
        
        # Freeze all the layers before the `fine_tune_at` layer
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        model.compile(
            optimizer=Adam(learning_rate=0.0001/10),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Continue training
        fine_tune_epochs = 3
        total_epochs = EPOCHS + fine_tune_epochs
        
        history_fine = model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=total_epochs,
            initial_epoch=history.epoch[-1],
            validation_data=validation_generator,
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save the model
        print(f"\n💾 Saving model to {model_save_path}...")
        model.save(str(model_save_path))
        
        # Save class indices for later use
        class_indices_path = model_save_path.parent / "class_indices.json"
        import json
        with open(class_indices_path, 'w') as f:
            json.dump(train_generator.class_indices, f)
        
        print(f"💾 Class indices saved to {class_indices_path}")
        
        # Print training results
        final_train_acc = history_fine.history['accuracy'][-1]
        final_val_acc = history_fine.history['val_accuracy'][-1]
        
        print(f"\n📈 Training Results:")
        print(f"  Final Training Accuracy: {final_train_acc:.3f}")
        print(f"  Final Validation Accuracy: {final_val_acc:.3f}")
        
        # Test prediction on a sample
        print(f"\n🧪 Testing model prediction...")
        
        # Get a sample image
        sample_batch = next(validation_generator)
        sample_image = sample_batch[0][0:1]  # First image from batch
        sample_label = sample_batch[1][0]    # Corresponding label
        
        # Make prediction
        prediction = model.predict(sample_image, verbose=0)
        predicted_class_idx = np.argmax(prediction[0])
        actual_class_idx = np.argmax(sample_label)
        
        # Get class names
        idx_to_class = {v: k for k, v in train_generator.class_indices.items()}
        predicted_class = idx_to_class[predicted_class_idx]
        actual_class = idx_to_class[actual_class_idx]
        
        print(f"  Predicted: {predicted_class} (confidence: {prediction[0][predicted_class_idx]:.3f})")
        print(f"  Actual: {actual_class}")
        print(f"  Correct: {'✅' if predicted_class == actual_class else '❌'}")
        
        print(f"\n🎉 Model training completed successfully!")
        print(f"🚀 Model ready for use in the application!")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 Make sure TensorFlow is installed: pip install tensorflow")
        return False
    except Exception as e:
        print(f"❌ Training error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = train_fast_model()
    sys.exit(0 if success else 1)