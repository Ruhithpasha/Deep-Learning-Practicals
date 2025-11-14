import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import make_classification, make_moons, make_circles
from sklearn.model_selection import train_test_split
import os

"""
This program demonstrates a complete implementation of a neural network from scratch using the 
backpropagation algorithm. It shows how neural networks learn patterns from data through 
forward propagation, error calculation, and backward weight updates.
"""
class SimpleNeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2

    def backward(self, X, y, learning_rate=0.1):
        m = X.shape[0]

        # Calculate gradients
        dz2 = self.a2 - y
        dW2 = (1 / m) * np.dot(self.a1.T, dz2)
        db2 = (1 / m) * np.sum(dz2, axis=0, keepdims=True)

        dz1 = np.dot(dz2, self.W2.T) * self.sigmoid_derivative(self.a1)
        dW1 = (1 / m) * np.dot(X.T, dz1)
        db1 = (1 / m) * np.sum(dz1, axis=0, keepdims=True)

        # Update weights
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    def train(self, X, y, epochs=1000, learning_rate=0.1):
        losses = []
        for epoch in range(epochs):
            # Forward propagation
            output = self.forward(X)

            # Calculate loss
            loss = -np.mean(y * np.log(output + 1e-8) + (1 - y) * np.log(1 - output + 1e-8))
            losses.append(loss)

            # Backward propagation
            self.backward(X, y, learning_rate)

            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")

        return losses


# Create multiple datasets for demonstration
def generate_datasets():
    """Generate different types of classification datasets"""
    np.random.seed(42)

    # Dataset 1: Linear classification
    X_linear, y_linear = make_classification(
        n_samples=1000, n_features=2, n_redundant=0,
        n_informative=2, n_clusters_per_class=1,
        random_state=42
    )
    y_linear = y_linear.reshape(-1, 1)

    # Dataset 2: Moons (non-linear)
    X_moons, y_moons = make_moons(n_samples=1000, noise=0.1, random_state=42)
    y_moons = y_moons.reshape(-1, 1)

    # Dataset 3: Circles (non-linear)
    X_circles, y_circles = make_circles(n_samples=1000, noise=0.1, factor=0.5, random_state=42)
    y_circles = y_circles.reshape(-1, 1)

    datasets = {
        'Linear': (X_linear, y_linear),
        'Moons': (X_moons, y_moons),
        'Circles': (X_circles, y_circles)
    }

    return datasets


# Generate datasets
datasets = generate_datasets()

# Create directory for saving files
os.makedirs('neural_network_data', exist_ok=True)

# Save datasets as CSV files and display information
print("=" * 60)
print("NEURAL NETWORK DATASETS INFORMATION")
print("=" * 60)

for dataset_name, (X, y) in datasets.items():
    # Create DataFrame
    df = pd.DataFrame({
        'Feature1': X[:, 0],
        'Feature2': X[:, 1],
        'Target': y.flatten()
    })

    # Save to CSV
    filename = f'neural_network_data/{dataset_name.lower()}_dataset.csv'
    df.to_csv(filename, index=False)

    # Display dataset information
    print(f"\n{dataset_name} Dataset:")
    print(f"Shape: {X.shape}")
    print(f"Classes: {np.unique(y)}")
    print(f"Class distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for cls, count in zip(unique, counts):
        print(f"  Class {cls}: {count} samples ({count / len(y) * 100:.1f}%)")
    print(f"Saved as: {filename}")

    # Display first few rows
    print(f"\nFirst 5 rows:")
    print(df.head())
    print("-" * 50)

# Let's use the Linear dataset for training
dataset_name = 'Linear'
X, y = datasets[dataset_name]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nUsing {dataset_name} dataset for training:")
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Create and train network
print("\nTraining Neural Network...")
nn = SimpleNeuralNetwork(input_size=2, hidden_size=4, output_size=1)
losses = nn.train(X_train, y_train, epochs=1000, learning_rate=0.1)

# Make predictions
train_predictions = nn.forward(X_train)
test_predictions = nn.forward(X_test)

# Convert probabilities to class predictions
train_pred_classes = (train_predictions > 0.5).astype(int)
test_pred_classes = (test_predictions > 0.5).astype(int)

# Calculate accuracies
train_accuracy = np.mean(train_pred_classes == y_train)
test_accuracy = np.mean(test_pred_classes == y_test)

print(f"\nFinal Results:")
print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy * 100:.2f}%)")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")

# Enhanced Visualization
plt.figure(figsize=(20, 12))

# Plot 1: Dataset visualization (all datasets)
plt.subplot(2, 3, 1)
for i, (name, (X_d, y_d)) in enumerate(datasets.items()):
    plt.scatter(X_d[:, 0], X_d[:, 1], c=y_d.flatten(), alpha=0.7,
                label=name, cmap='viridis')
plt.title('All Generated Datasets')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Training dataset with decision boundary
plt.subplot(2, 3, 2)
h = 0.02
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

# Predict for meshgrid points
Z = nn.forward(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdBu)
plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train.flatten(),
            edgecolors='k', cmap=plt.cm.RdBu)
plt.title(f'Decision Boundary - {dataset_name} Dataset\n(Training Data)')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.grid(True, alpha=0.3)

# Plot 3: Training loss over time
plt.subplot(2, 3, 3)
plt.plot(losses, linewidth=2)
plt.title('Training Loss Over Time')
plt.xlabel('Epoch')
plt.ylabel('Binary Cross-Entropy Loss')
plt.grid(True, alpha=0.3)
plt.yscale('log')  # Log scale to see details

# Plot 4: Actual vs Predicted (Training)
plt.subplot(2, 3, 4)
plt.scatter(range(len(y_train)), y_train, c='blue', label='Actual', alpha=0.6, s=50)
plt.scatter(range(len(train_pred_classes)), train_pred_classes,
            c='red', label='Predicted', alpha=0.6, s=30)
plt.title(f'Training: Actual vs Predicted\n(Accuracy: {train_accuracy:.3f})')
plt.xlabel('Sample Index')
plt.ylabel('Class')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 5: Actual vs Predicted (Test)
plt.subplot(2, 3, 5)
plt.scatter(range(len(y_test)), y_test, c='blue', label='Actual', alpha=0.6, s=50)
plt.scatter(range(len(test_pred_classes)), test_pred_classes,
            c='red', label='Predicted', alpha=0.6, s=30)
plt.title(f'Test: Actual vs Predicted\n(Accuracy: {test_accuracy:.3f})')
plt.xlabel('Sample Index')
plt.ylabel('Class')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 6: Confidence scores distribution
plt.subplot(2, 3, 6)
plt.hist(train_predictions[y_train.flatten() == 0], bins=20, alpha=0.7,
         label='Class 0', color='blue')
plt.hist(train_predictions[y_train.flatten() == 1], bins=20, alpha=0.7,
         label='Class 1', color='red')
plt.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')
plt.title('Prediction Confidence Distribution')
plt.xlabel('Prediction Probability')
plt.ylabel('Frequency')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional: Create a detailed dataset analysis
print("\n" + "=" * 60)
print("DETAILED DATASET ANALYSIS")
print("=" * 60)

for dataset_name, (X_d, y_d) in datasets.items():
    df = pd.DataFrame({
        'Feature1': X_d[:, 0],
        'Feature2': X_d[:, 1],
        'Target': y_d.flatten()
    })

    print(f"\n{dataset_name} Dataset Statistics:")
    print(df.describe())

    # Correlation matrix
    correlation = df.corr()
    print(f"\nCorrelation Matrix:")
    print(correlation)

# Save training results
results_df = pd.DataFrame({
    'epoch': range(len(losses)),
    'loss': losses
})
results_df.to_csv('neural_network_data/training_history.csv', index=False)

# Save model predictions
predictions_df = pd.DataFrame({
    'feature1_test': X_test[:, 0],
    'feature2_test': X_test[:, 1],
    'actual': y_test.flatten(),
    'predicted_prob': test_predictions.flatten(),
    'predicted_class': test_pred_classes.flatten()
})
predictions_df.to_csv('neural_network_data/model_predictions.csv', index=False)

print(f"\nFiles saved in 'neural_network_data' folder:")
print("1. linear_dataset.csv - Main dataset used for training")
print("2. moons_dataset.csv - Non-linear moon-shaped dataset")
print("3. circles_dataset.csv - Non-linear circular dataset")
print("4. training_history.csv - Loss values during training")
print("5. model_predictions.csv - Model predictions on test set")

print(f"\nYou can open these CSV files in Excel or any spreadsheet software")
print(f"to examine the data and understand the patterns!")