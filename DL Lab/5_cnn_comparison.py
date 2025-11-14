import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import time
import os

print("TensorFlow version:", tf.__version__)

# Load CIFAR-10 dataset
print("Loading CIFAR-10 dataset...")
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()

# Preprocess data
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
y_train_categorical = keras.utils.to_categorical(y_train, 10)
y_test_categorical = keras.utils.to_categorical(y_test, 10)

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

print(f"Dataset loaded: {X_train.shape[0]} training, {X_test.shape[0]} test samples")


def create_all_models():
    """Create all CNN architectures including ResNet"""

    def create_simple_cnn():
        """A basic CNN for comparison"""
        model = keras.Sequential([
            keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(10, activation='softmax')
        ], name='SimpleCNN')
        return model

    def create_mini_alexnet():
        """Create a simplified version of AlexNet"""
        model = keras.Sequential([
            keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(10, activation='softmax')
        ], name='AlexNet')
        return model

    def create_mini_vgg():
        """Create a simplified version of VGG"""
        model = keras.Sequential([
            keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
            keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),

            keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            keras.layers.MaxPooling2D((2, 2)),

            keras.layers.Flatten(),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(10, activation='softmax')
        ], name='VGG')
        return model

    def create_resnet_block(x, filters, kernel_size=3):
        """Create a residual block for ResNet"""
        shortcut = x

        # Main path
        x = keras.layers.Conv2D(filters, kernel_size, padding='same')(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation('relu')(x)

        x = keras.layers.Conv2D(filters, kernel_size, padding='same')(x)
        x = keras.layers.BatchNormalization()(x)

        # Shortcut connection
        if shortcut.shape[-1] != filters:
            shortcut = keras.layers.Conv2D(filters, (1, 1), padding='same')(shortcut)
            shortcut = keras.layers.BatchNormalization()(shortcut)

        # Add shortcut to main path
        x = keras.layers.Add()([x, shortcut])
        x = keras.layers.Activation('relu')(x)
        return x

    def create_mini_resnet():
        """Create a simplified ResNet architecture"""
        inputs = keras.layers.Input(shape=(32, 32, 3))

        # Initial conv layer
        x = keras.layers.Conv2D(32, (3, 3), padding='same')(inputs)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation('relu')(x)

        # Residual blocks
        x = create_resnet_block(x, 32)
        x = keras.layers.MaxPooling2D((2, 2))(x)

        x = create_resnet_block(x, 64)
        x = keras.layers.MaxPooling2D((2, 2))(x)

        x = create_resnet_block(x, 128)

        # Final layers
        x = keras.layers.GlobalAveragePooling2D()(x)
        x = keras.layers.Dense(128, activation='relu')(x)
        x = keras.layers.Dropout(0.3)(x)
        outputs = keras.layers.Dense(10, activation='softmax')(x)

        model = keras.Model(inputs, outputs, name='ResNet')
        return model

    # Create all models
    models = {
        'SimpleCNN': create_simple_cnn(),
        'AlexNet': create_mini_alexnet(),
        'VGG': create_mini_vgg(),
        'ResNet': create_mini_resnet()
    }

    return models


def quick_train_models(models, X_train, y_train, X_test, y_test, epochs=3):
    """Quickly train all models for comparison"""
    history_dict = {}
    trained_models = {}

    print("Quick training models for comparison...")

    for name, model in models.items():
        print(f"\n🏃 Training {name}...")
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        # Use small subset for quick training
        history = model.fit(
            X_train[:2000], y_train[:2000],
            epochs=epochs,
            batch_size=32,
            validation_data=(X_test[:500], y_test[:500]),
            verbose=0
        )

        history_dict[name] = history
        trained_models[name] = model
        print(f"✅ {name} trained - Final val accuracy: {history.history['val_accuracy'][-1]:.3f}")

    return trained_models, history_dict


def comprehensive_comparison(trained_models, history_dict):
    """Create comprehensive visualizations comparing all models"""

    performance_metrics = {}
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    model_names = list(trained_models.keys())

    # Calculate performance metrics
    for name, model in trained_models.items():
        # Model size
        trainable_params = np.sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])

        # Inference speed
        test_samples = X_test[:100]
        start_time = time.time()
        model.predict(test_samples, verbose=0)
        inference_time = (time.time() - start_time) * 1000  # ms

        # Accuracy
        final_accuracy = history_dict[name].history['val_accuracy'][-1]

        performance_metrics[name] = {
            'parameters': trainable_params,
            'inference_time_ms': inference_time,
            'final_accuracy': final_accuracy
        }

    # Create comprehensive visualization
    plt.figure(figsize=(20, 16))

    # 1. Training Accuracy Comparison
    plt.subplot(3, 4, 1)
    for i, (name, history) in enumerate(history_dict.items()):
        plt.plot(history.history['accuracy'], color=colors[i], linewidth=2.5,
                 label=name, marker='o', markersize=4)
    plt.title('📈 Training Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 2. Validation Accuracy Comparison
    plt.subplot(3, 4, 2)
    for i, (name, history) in enumerate(history_dict.items()):
        plt.plot(history.history['val_accuracy'], color=colors[i], linewidth=2.5,
                 label=name, marker='s', markersize=4)
    plt.title('📊 Validation Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 3. Model Size Comparison
    plt.subplot(3, 4, 3)
    model_sizes = [metrics['parameters'] for metrics in performance_metrics.values()]
    bars = plt.bar(model_names, model_sizes, color=colors[:len(model_names)], alpha=0.7)
    plt.title('💾 Model Size (Parameters)', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Parameters')
    plt.xticks(rotation=45)
    for bar, size in zip(bars, model_sizes):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height,
                 f'{size / 1000:.0f}K', ha='center', va='bottom', fontweight='bold')

    # 4. Inference Speed Comparison
    plt.subplot(3, 4, 4)
    inference_times = [metrics['inference_time_ms'] for metrics in performance_metrics.values()]
    bars = plt.bar(model_names, inference_times, color=colors[:len(model_names)], alpha=0.7)
    plt.title('⚡ Inference Speed', fontsize=14, fontweight='bold')
    plt.ylabel('Time (milliseconds)')
    plt.xticks(rotation=45)
    for bar, time_val in zip(bars, inference_times):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height,
                 f'{time_val:.1f}ms', ha='center', va='bottom', fontweight='bold')

    # 5. Final Accuracy Comparison
    plt.subplot(3, 4, 5)
    final_accuracies = [metrics['final_accuracy'] for metrics in performance_metrics.values()]
    bars = plt.bar(model_names, final_accuracies, color=colors[:len(model_names)], alpha=0.7)
    plt.title('🎯 Final Validation Accuracy', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    for bar, acc in zip(bars, final_accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height,
                 f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')

    # 6. Complexity vs Accuracy Scatter
    plt.subplot(3, 4, 6)
    complexities = [metrics['parameters'] for metrics in performance_metrics.values()]
    accuracies = [metrics['final_accuracy'] for metrics in performance_metrics.values()]

    plt.scatter(complexities, accuracies, s=200, c=colors[:len(model_names)], alpha=0.7)
    plt.title('🔄 Complexity vs Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Parameters')
    plt.ylabel('Validation Accuracy')
    plt.grid(True, alpha=0.3)

    # Add labels for each point
    for i, (name, x, y) in enumerate(zip(model_names, complexities, accuracies)):
        plt.annotate(name, (x, y), xytext=(10, 10), textcoords='offset points',
                     fontweight='bold', fontsize=9,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[i], alpha=0.1))

    # 7. Loss Comparison
    plt.subplot(3, 4, 7)
    for i, (name, history) in enumerate(history_dict.items()):
        plt.plot(history.history['loss'], color=colors[i], linewidth=2,
                 label=f'{name} Train', linestyle='-')
        plt.plot(history.history['val_loss'], color=colors[i], linewidth=2,
                 label=f'{name} Val', linestyle='--')
    plt.title('📉 Training & Validation Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 8. Sample Predictions Comparison
    plt.subplot(3, 4, 8)
    sample_idx = np.random.randint(len(X_test))
    sample_image = X_test[sample_idx]
    true_label = class_names[y_test[sample_idx][0]]

    plt.imshow(sample_image)
    plt.title(f'Sample Image\nTrue: {true_label}', fontweight='bold')
    plt.axis('off')

    # Add predictions from all models
    prediction_text = "Model Predictions:\n"
    for name, model in trained_models.items():
        prediction = model.predict(sample_image.reshape(1, 32, 32, 3), verbose=0)
        pred_class = np.argmax(prediction[0])
        confidence = np.max(prediction[0])
        status = "✓" if class_names[pred_class] == true_label else "✗"
        prediction_text += f"{status} {name}: {class_names[pred_class]} ({confidence:.2f})\n"

    plt.text(0.5, -0.4, prediction_text, transform=plt.gca().transAxes,
             fontsize=8, ha='center', va='top',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.7))

    # 9. Architecture Efficiency Score
    plt.subplot(3, 4, 9)
    efficiency_scores = []
    for name, metrics in performance_metrics.items():
        # Efficiency score: accuracy per parameter (higher is better)
        efficiency = (metrics['final_accuracy'] * 1000) / (metrics['parameters'] / 1000)
        efficiency_scores.append(efficiency)

    bars = plt.bar(model_names, efficiency_scores, color=colors[:len(model_names)], alpha=0.7)
    plt.title('🏆 Architecture Efficiency', fontsize=14, fontweight='bold')
    plt.ylabel('Efficiency Score\n(Accuracy per 1K params)')
    plt.xticks(rotation=45)
    for bar, score in zip(bars, efficiency_scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height,
                 f'{score:.2f}', ha='center', va='bottom', fontweight='bold')

    # 10. Training Time Comparison (simulated)
    plt.subplot(3, 4, 10)
    # Simulate training times based on model complexity
    training_times = [metrics['parameters'] / 50000 for metrics in performance_metrics.values()]
    bars = plt.bar(model_names, training_times, color=colors[:len(model_names)], alpha=0.7)
    plt.title('⏱️ Relative Training Time', fontsize=14, fontweight='bold')
    plt.ylabel('Relative Time Units')
    plt.xticks(rotation=45)
    for bar, time_val in zip(bars, training_times):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height,
                 f'{time_val:.1f}x', ha='center', va='bottom', fontweight='bold')

    # 11. Model Architecture Types
    plt.subplot(3, 4, 11)
    architecture_types = {
        'SimpleCNN': 'Basic Conv',
        'AlexNet': 'Deep Conv',
        'VGG': 'Very Deep',
        'ResNet': 'Residual'
    }

    # Create a simple architecture visualization
    depth_complexity = [1, 3, 4, 5]  # Relative depth
    bars = plt.bar(model_names, depth_complexity, color=colors[:len(model_names)], alpha=0.7)
    plt.title('🏗️ Architecture Depth', fontsize=14, fontweight='bold')
    plt.ylabel('Relative Depth')
    plt.xticks(rotation=45)
    for bar, depth in zip(bars, depth_complexity):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height,
                 f'L{depth}', ha='center', va='bottom', fontweight='bold')

    # 12. Overall Performance Summary
    plt.subplot(3, 4, 12)
    # Calculate overall score (weighted combination of metrics)
    overall_scores = []
    for name, metrics in performance_metrics.items():
        score = (metrics['final_accuracy'] * 0.5 +
                 (1 / (metrics['parameters'] / 100000)) * 0.3 +
                 (1 / (metrics['inference_time_ms'] / 100)) * 0.2)
        overall_scores.append(score)

    bars = plt.bar(model_names, overall_scores, color=colors[:len(model_names)], alpha=0.7)
    plt.title('🏅 Overall Performance Score', fontsize=14, fontweight='bold')
    plt.ylabel('Performance Score')
    plt.xticks(rotation=45)
    for bar, score in zip(bars, overall_scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height,
                 f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.show()

    return performance_metrics


def print_detailed_comparison(performance_metrics):
    """Print detailed comparison table"""
    print("\n" + "=" * 100)
    print("DETAILED CNN ARCHITECTURES COMPARISON")
    print("=" * 100)

    headers = ["Model", "Parameters", "Inference Time", "Accuracy", "Efficiency", "Overall Score"]
    print(f"\n{headers[0]:<12} {headers[1]:<12} {headers[2]:<15} {headers[3]:<10} {headers[4]:<12} {headers[5]:<12}")
    print("-" * 90)

    for name, metrics in performance_metrics.items():
        params = metrics['parameters']
        inference_time = metrics['inference_time_ms']
        accuracy = metrics['final_accuracy']
        efficiency = (accuracy * 1000) / (params / 1000)
        overall_score = (accuracy * 0.5 + (1 / (params / 100000)) * 0.3 + (1 / (inference_time / 100)) * 0.2)

        print(
            f"{name:<12} {params:<12,} {inference_time:<8.1f} ms    {accuracy:<8.4f} {efficiency:<12.2f} {overall_score:<12.3f}")


# Main execution
print("🚀 Starting Comprehensive CNN Architectures Comparison...")
print("This includes: SimpleCNN, AlexNet, VGG, and ResNet")

# Create all models
models = create_all_models()

# Quick train for comparison
trained_models, history_dict = quick_train_models(
    models, X_train, y_train_categorical, X_test, y_test_categorical, epochs=3
)

# Create comprehensive visualizations
performance_metrics = comprehensive_comparison(trained_models, history_dict)

# Print detailed comparison
print_detailed_comparison(performance_metrics)

# Save models
print("\n💾 Saving trained models...")
for name, model in trained_models.items():
    filename = f"{name.lower()}_cifar10_model.h5"
    model.save(filename)
    print(f"Saved: {filename}")

print("\n🎉 COMPARISON COMPLETED!")
print("All four CNN architectures have been compared:")
print("• SimpleCNN - Basic convolutional network")
print("• AlexNet   - Deeper architecture with larger filters")
print("• VGG       - Very deep with small 3x3 filters")
print("• ResNet    - Residual connections for very deep networks")