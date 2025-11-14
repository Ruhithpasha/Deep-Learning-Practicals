import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.optimizers import SGD, Adam, RMSprop


# Generate sample data
def generate_complex_data(n_samples=1000):
    np.random.seed(42)
    X = np.random.randn(n_samples, 2)
    # Create a non-linear decision boundary
    y = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1).astype(int)
    return X, y


X, y = generate_complex_data()
y = keras.utils.to_categorical(y, 2)

# Split data
split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]


# Define model architecture
def create_model(optimizer):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(2,)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(2, activation='softmax')
    ])

    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


# Define optimizers to compare
optimizers = {
    'SGD': SGD(learning_rate=0.01),
    'SGD with Momentum': SGD(learning_rate=0.01, momentum=0.9),
    'Adam': Adam(learning_rate=0.001),
    'RMSprop': RMSprop(learning_rate=0.001)
}

# Train models with different optimizers
history_dict = {}
for opt_name, optimizer in optimizers.items():
    print(f"Training with {opt_name}...")
    model = create_model(optimizer)
    history = model.fit(X_train, y_train,
                        epochs=50,
                        batch_size=32,
                        validation_data=(X_test, y_test),
                        verbose=0)
    history_dict[opt_name] = history

# Visualization
plt.figure(figsize=(15, 10))

# Plot 1: Training accuracy
plt.subplot(2, 2, 1)
for opt_name, history in history_dict.items():
    plt.plot(history.history['accuracy'], label=opt_name)
plt.title('Training Accuracy by Optimizer')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Validation accuracy
plt.subplot(2, 2, 2)
for opt_name, history in history_dict.items():
    plt.plot(history.history['val_accuracy'], label=opt_name)
plt.title('Validation Accuracy by Optimizer')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Training loss
plt.subplot(2, 2, 3)
for opt_name, history in history_dict.items():
    plt.plot(history.history['loss'], label=opt_name)
plt.title('Training Loss by Optimizer')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 4: Validation loss
plt.subplot(2, 2, 4)
for opt_name, history in history_dict.items():
    plt.plot(history.history['val_loss'], label=opt_name)
plt.title('Validation Loss by Optimizer')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# Create decision boundary visualization
def plot_decision_boundary(model, X, y, ax, title):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = np.argmax(Z, axis=1)
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdYlBu)
    scatter = ax.scatter(X[:, 0], X[:, 1], c=np.argmax(y, axis=1),
                         cmap=plt.cm.RdYlBu, edgecolors='k')
    ax.set_title(title)
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')


# Plot decision boundaries for each optimizer
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel()

for i, (opt_name, optimizer) in enumerate(optimizers.items()):
    model = create_model(optimizer)
    model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)
    plot_decision_boundary(model, X_test, y_test, axes[i], f'{opt_name}')

plt.tight_layout()
plt.show()

# Print final performance comparison
print("\nFinal Validation Accuracy Comparison:")
for opt_name, history in history_dict.items():
    final_acc = history.history['val_accuracy'][-1]
    print(f"{opt_name}: {final_acc:.4f}")