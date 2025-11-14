import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import pickle
import os
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

print("TensorFlow version:", tf.__version__)

# FIXED: Remove .py extension or use proper folder path
CIFAR10_PATH = "cifar-10-batches-py"  # Remove the .py extension since it's a folder


def load_cifar10_from_local():
    """Load CIFAR-10 dataset from local folder"""

    def unpickle(file):
        with open(file, 'rb') as fo:
            dict = pickle.load(fo, encoding='bytes')
        return dict

    print(f"Loading CIFAR-10 from: {CIFAR10_PATH}")

    # Check if folder exists
    if not os.path.exists(CIFAR10_PATH):
        print(f"Error: Folder '{CIFAR10_PATH}' not found!")
        print("Available files and folders in current directory:")
        print(os.listdir('.'))
        return None

    # List files in the directory
    files = os.listdir(CIFAR10_PATH)
    print(f"Files found: {files}")

    # Load training data
    x_train = []
    y_train = []

    # Load all training batches
    for i in range(1, 6):
        batch_file = f"data_batch_{i}"
        batch_path = os.path.join(CIFAR10_PATH, batch_file)

        if not os.path.exists(batch_path):
            print(f"Error: {batch_file} not found!")
            return None

        print(f"Loading {batch_file}...")
        batch_dict = unpickle(batch_path)

        if i == 1:
            x_train = batch_dict[b'data']
            y_train = batch_dict[b'labels']
        else:
            x_train = np.vstack((x_train, batch_dict[b'data']))
            y_train = np.hstack((y_train, batch_dict[b'labels']))

    # Load test data
    test_batch_path = os.path.join(CIFAR10_PATH, 'test_batch')
    if not os.path.exists(test_batch_path):
        print("Error: test_batch not found!")
        return None

    print("Loading test_batch...")
    test_dict = unpickle(test_batch_path)
    x_test = test_dict[b'data']
    y_test = np.array(test_dict[b'labels'])

    # Reshape data from (10000, 3072) to (10000, 32, 32, 3)
    x_train = x_train.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    x_test = x_test.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    # Reshape labels
    y_train = y_train.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)

    print("✓ Dataset loaded successfully!")
    print(f"Training data shape: {x_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Test data shape: {x_test.shape}")
    print(f"Test labels shape: {y_test.shape}")

    return (x_train, y_train), (x_test, y_test)


# First, let's check what files/folders you actually have
print("Checking current directory structure...")
current_files = os.listdir('.')
print("Files and folders in current directory:")
for item in current_files:
    print(f"  - {item}")

# Try to load the dataset
try:
    (X_train, y_train), (X_test, y_test) = load_cifar10_from_local()

    # If loading failed, try alternative paths
    if (X_train, y_train) is None:
        print("\nTrying alternative folder names...")

        # Try common folder names
        possible_paths = [
            "cifar-10-batches-py",
            "cifar-10-batches",
            "cifar-10",
            "cifar10"
        ]

        for path in possible_paths:
            CIFAR10_PATH = path
            print(f"Trying: {path}")
            (X_train, y_train), (X_test, y_test) = load_cifar10_from_local()
            if (X_train, y_train) is not None:
                break

    # If still None, use Keras download as fallback
    if (X_train, y_train) is None:
        print("\nUsing Keras built-in download...")
        (X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
        print("✓ Dataset downloaded via Keras")

except Exception as e:
    print(f"Error loading dataset: {e}")
    print("Using Keras fallback...")
    (X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()

# Continue with the rest of the code...
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

print(f"\nDataset successfully loaded!")
print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

# Rest of your CNN code continues here...
# Normalize data
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

# Convert to categorical
y_train_categorical = keras.utils.to_categorical(y_train, 10)
y_test_categorical = keras.utils.to_categorical(y_test, 10)


# Display sample images
def show_samples(X, y, class_names, num_samples=12):
    plt.figure(figsize=(15, 6))
    indices = np.random.choice(len(X), num_samples, replace=False)

    for i, idx in enumerate(indices):
        plt.subplot(2, 6, i + 1)
        plt.imshow(X[idx])
        plt.title(f'{class_names[y[idx][0]]}')
        plt.axis('off')

    plt.suptitle('CIFAR-10 Sample Images', fontsize=16)
    plt.tight_layout()
    plt.show()


show_samples(X_train, y_train, class_names)

# Build simple CNN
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
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("\nTraining CNN...")
history = model.fit(X_train, y_train_categorical,
                    epochs=5,  # Reduced for quick testing
                    batch_size=64,
                    validation_data=(X_test, y_test_categorical),
                    verbose=1)

# Evaluate
test_loss, test_accuracy = model.evaluate(X_test, y_test_categorical, verbose=0)
print(f"\nTest Accuracy: {test_accuracy:.4f}")

# Plot results
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.legend()
plt.tight_layout()
plt.show()

print("🎉 CNN Training Completed!")